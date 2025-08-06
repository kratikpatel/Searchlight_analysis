# Step 1: Setup & Imports
import os
import numpy as np
import scipy.io as sio                                  #for loading .mat files
import nibabel as nib                                   #Using this instead of ConvertMat2Img2
from nilearn.input_data import NiftiSpheresMasker       #for extracting sphere data
from sklearn.svm import SVC                             #SVM classifier
from sklearn.model_selection import StratifiedKFold     #for k-fold cross-validation
from sklearn.preprocessing import StandardScaler        #z-scoring data
from joblib import Parallel, delayed                    #for parallel processing
from statsmodels.stats.multitest import fdrcorrection   #for FDR correction
import pickle                                           #for checkpoint saves
import warnings                                         #Suppress unnecessary warnings
from scipy.stats import norm                            #for statistical calculations
import multiprocessing


warnings.filterwarnings("ignore", category=UserWarning)

# Parameters
ROI_RADIUS_MM = 6           # Sphere radius in mm
NUM_OUTER_REPEATS = 10      # Same as MATLAB code
MAX_WORKERS = 20            # Max parallel workers
NUM_SUBJECTS = 1           # Total subjects
BATCH_SIZE = 1000           # Voxels per batch

# Paths
MAIN_PATH = r"N:\Experimental_Data\Ke Bo\Project_IAPS\fMRI\code\fMRI\FMRIPreprocess_All\Beta_Leaveoneout"
PL_NT_OUTPUT_DIR = r"N:\Experimental_Data\kratik\IAPS\fMRI Analysis\Decoding Analysis\Spotlight Analysis\Beta_LeaveOneOut\PleasantNeutral"
UP_NT_OUTPUT_DIR = r"N:\Experimental_Data\kratik\IAPS\fMRI Analysis\Decoding Analysis\Spotlight Analysis\Beta_LeaveOneOut\UnpleasantNeutral"
REFERENCE_IMAGE_PATH = r"N:\Experimental_Data\Max Lobel\Lihan Cui - Fear Conditioning Project\CSvCS_t_score_heatmap.img"

# Output directories
os.makedirs(PL_NT_OUTPUT_DIR, exist_ok=True)
os.makedirs(UP_NT_OUTPUT_DIR, exist_ok=True)

print("Pleasant vs Neutral outputs will be saved to:", PL_NT_OUTPUT_DIR)
print("Unpleasant vs Neutral outputs will be saved to:", UP_NT_OUTPUT_DIR)

ref_img = nib.load(REFERENCE_IMAGE_PATH)
affine = ref_img.affine
header = ref_img.header

#Helper function to process each voxel
def process_voxel(voxel_idx, Index, offset_x, offset_y, offset_z, Task1, Task2, ROI_RADIUS_MM):
    try:
        # Get voxel coordinates from index
        x, y, z = np.unravel_index(Index[voxel_idx], (53, 63, 46))
        center = np.array([x, y, z])

        # Create ROI mask using precomputed offsets
        roi_x = center[0] + offset_x
        roi_y = center[1] + offset_y
        roi_z = center[2] + offset_z

        # Keep only valid coordinates within brain volume
        valid = (
            (roi_x >= 0) & (roi_x < 53) &
            (roi_y >= 0) & (roi_y < 63) &
            (roi_z >= 0) & (roi_z < 46)
        )
        roi_x, roi_y, roi_z = roi_x[valid], roi_y[valid], roi_z[valid]

        # Convert ROI coords to flat indices
        mask_index = np.ravel_multi_index((roi_x, roi_y, roi_z), (53, 63, 46))

        # Extract ROI data
        Ntm = Task2[mask_index, :]
        Upm = Task1[mask_index, :]

        # Remove NaNs
        Ntr = Ntm[~np.isnan(Ntm[:, 0]), :].T
        Upr = Upm[~np.isnan(Upm[:, 0]), :].T

        # Check data size
        if Ntr.shape[0] < 5 or Upr.shape[0] < 5:
            return np.nan

        # Combine and z-score
        CombinedData = np.vstack((Upr, Ntr))
        scaler = StandardScaler(with_mean=True, with_std=True)
        ZScoredData = scaler.fit_transform(CombinedData)

        # Labels (-1 for Task1, 1 for Task2)
        Labels = np.concatenate((-np.ones(Upr.shape[0]), np.ones(Ntr.shape[0])))

        # Cross-validation
        all_accuracies = []
        for rep in range(NUM_OUTER_REPEATS):
            skf = StratifiedKFold(n_splits=5, shuffle=True, random_state=rep*1000 + voxel_idx)
            fold_accuracies = []

            for train_idx, test_idx in skf.split(ZScoredData, Labels):
                train_labels = Labels[train_idx]
                if len(np.unique(train_labels)) < 2:
                    continue

                clf = SVC(kernel='linear', C=1)
                clf.fit(ZScoredData[train_idx], train_labels)
                preds = clf.predict(ZScoredData[test_idx])
                acc = 100 * np.mean(preds == Labels[test_idx])
                fold_accuracies.append(acc)

            if fold_accuracies:
                all_accuracies.append(np.mean(fold_accuracies))

        return np.mean(all_accuracies) if all_accuracies else np.nan

    except Exception:
        return np.nan

# Helper function to save NIfTI maps 
def save_brain_map(data, filename):
    try:
        img = nib.Nifti1Image(data, affine, header)
        nib.save(img, filename + ".nii.gz")  # Compressed NIfTI
    except Exception as e:
        print(f"Error saving brain map for {filename}: {e}")

decoding_tasks = ["pleasantVSneutral", "unpleasantVSneutral"]
for task in decoding_tasks: 
    if task == "pleasantVSneutral":
        output_dir = PL_NT_OUTPUT_DIR
    else:
        output_dir = UP_NT_OUTPUT_DIR

    subjects_maps_dir = os.path.join(output_dir, "Individual Subject Maps")
    os.makedirs(subjects_maps_dir, exist_ok=True)
    full_results_file = os.path.join(output_dir, "SlideAcc_full_results.mat")

    if os.path.isfile(full_results_file):
        data = sio.loadmat(full_results_file)
        SlideAcc = data['SlideAcc']
        last_completed_sub = int(data['last_completed_subject'][0][0])
        start_subject = last_completed_sub + 1
        print(f"Resuming from subject {start_subject}")
    else:
        start_subject = 1
        SlideAcc = np.full((NUM_SUBJECTS, 53*63*46), np.nan)
        last_completed_sub = 1


    for x in range(start_subject, NUM_SUBJECTS+1):
        try:
            try:
                # Define file paths first
                if task == "pleasantVSneutral":
                    task_file_1 = os.path.join(MAIN_PATH, f"Pl{x}.mat")
                else:
                    task_file_1 = os.path.join(MAIN_PATH, f"Up{x}.mat")

                task_file_2 = os.path.join(MAIN_PATH, f"Nt{x}.mat")

                # Check if files exist before loading
                if not os.path.isfile(task_file_1):
                    print(f"File of subject {x} not found: {task_file_1}")
                    continue
                if not os.path.isfile(task_file_2):
                    print(f"File of subject {x} not found: {task_file_2}")
                    continue

                # Load files
                task1_data = sio.loadmat(task_file_1)
                task1 = task1_data['Pl'] if task == "pleasantVSneutral" else task1_data['Up']

                task2_data = sio.loadmat(task_file_2)
                task2 = task2_data['Nt']

                print(f"Data loaded successfully for subject {x}")

            except Exception as e:
                print(f"Error loading data for subject {x}: {e}")
                continue

            Index = np.where(~np.isnan(task2[:, 0]))[0]  # 1D array of valid voxel indices
            total_voxels = len(Index)
            print(f"Processing {total_voxels} voxels using optimized cross-validation")

            # Prepare checkpoint
            checkpoint_file = os.path.join(output_dir, f"SlideAcc_subj{x}_checkpoint.pkl")

            if os.path.isfile(checkpoint_file):
                with open(checkpoint_file, 'rb') as f:
                    checkpoint_data = pickle.load(f)
                processed_voxels = checkpoint_data['processed_voxels']
                subject_acc_partial = checkpoint_data['subject_acc_partial']
                print(f"Found checkpoint. {np.sum(processed_voxels)} voxels already processed for subject {x}")
            else:
                processed_voxels = np.zeros(total_voxels, dtype=bool)
                subject_acc_partial = np.full((53 * 63 * 46,), np.nan)

            # Remaining voxels
            voxels_to_process = np.where(~processed_voxels)[0]
            num_remaining = len(voxels_to_process)
            print(f"Processing {num_remaining} remaining voxels for subject {x}")

            voxel_offset = int(np.ceil(ROI_RADIUS_MM / 3.0))  # in voxel units
            grid_range = np.arange(-voxel_offset, voxel_offset + 1)

            # Create full 3D cube of offsets
            offset_x, offset_y, offset_z = np.meshgrid(
                grid_range, grid_range, grid_range, indexing='ij'
            )

            # Flatten into 1D arrays
            offset_x = offset_x.flatten()
            offset_y = offset_y.flatten()
            offset_z = offset_z.flatten()

            # Compute Euclidean distance in mm
            offset_dist = np.sqrt(offset_x**2 + offset_y**2 + offset_z**2) * 3.0

            # Keep only offsets inside the sphere radius
            valid_mask = offset_dist <= ROI_RADIUS_MM
            offset_x = offset_x[valid_mask]
            offset_y = offset_y[valid_mask]
            offset_z = offset_z[valid_mask]

            print(f"Precomputed {len(offset_x)} ROI offsets within {ROI_RADIUS_MM} mm radius.")


            num_batches = int(np.ceil(num_remaining / BATCH_SIZE))

            for batch in range(num_batches):
                start_idx = batch * BATCH_SIZE
                end_idx = min((batch + 1) * BATCH_SIZE, num_remaining)
                current_batch = voxels_to_process[start_idx:end_idx]

                print(f"Processing batch {batch+1}/{num_batches} "
                    f"(voxels {start_idx+1} to {end_idx}) for subject {x}")

                # Parallel processing of voxels
                num_cores = multiprocessing.cpu_count()
                n_jobs = min(MAX_WORKERS, num_cores)
                batch_results = Parallel(n_jobs=n_jobs)(
                    delayed(process_voxel)(
                        v_idx, Index, offset_x, offset_y, offset_z,
                        task1, task2, ROI_RADIUS_MM
                    ) for v_idx in current_batch
                )

                # Update processed_voxels & subject_acc_partial
                for i, v_idx in enumerate(current_batch):
                    processed_voxels[v_idx] = True
                    if not np.isnan(batch_results[i]):
                        subject_acc_partial[Index[v_idx]] = batch_results[i]

            #Save checkpoint only once per subject to reduce the I/O overhead
            checkpoint_file = os.path.join(output_dir, f"SlideAcc_subj{x}_checkpoint.pkl")
            with open(checkpoint_file, 'wb') as f:
                pickle.dump({
                    'processed_voxels': processed_voxels,
                    'subject_acc_partial': subject_acc_partial
                }, f)
            print(f"Checkpoint saved for subject {x} after all batches.")

            SlideAcc[x - 1, :] = subject_acc_partial  

            # Update last completed subject
            last_completed_subject = x

            # Save subject results (Improvement for Python speed)
            subject_file_pkl = os.path.join(output_dir, f"SlideAcc_subj{x}_complete.pkl")
            with open(subject_file_pkl, 'wb') as f:
                pickle.dump({
                    'subject_acc_partial': subject_acc_partial,
                    'SubNum': x
                }, f)

            subject_file_mat = os.path.join(output_dir, f"SlideAcc_subj{x}_complete.mat")
            sio.savemat(subject_file_mat, {
                'subject_acc_partial': subject_acc_partial,
                'SubNum': x
            })

            # Save updated full results
            full_results_pkl = os.path.join(output_dir, "SlideAcc_full_results.pkl")
            with open(full_results_pkl, 'wb') as f:
                pickle.dump({
                    'SlideAcc': SlideAcc,
                    'last_completed_subject': last_completed_subject
                }, f)

            full_results_mat = os.path.join(output_dir, "SlideAcc_full_results.mat")
            sio.savemat(full_results_mat, {
                'SlideAcc': SlideAcc,
                'last_completed_subject': last_completed_subject
            })

            #Create brain maps
            print(f"Creating brain map for subject {x}")

            # Reshape once (Improvement #3)
            subject_acc_map = subject_acc_partial.reshape((53, 63, 46))


            # Raw accuracy map
            save_brain_map(subject_acc_map, os.path.join(subjects_maps_dir, f"subject{x}_accuracy"))

            # Accuracy map minus chance (50%)
            save_brain_map(subject_acc_map - 50, os.path.join(subjects_maps_dir, f"subject{x}_accuracy_50"))

            #Thresholded map (>55%)
            subject_thresh_map = subject_acc_map.copy()
            subject_thresh_map[subject_thresh_map < 55] = 0
            save_brain_map(subject_thresh_map, os.path.join(subjects_maps_dir, f"subject{x}_thresh55"))

            print(f"Completed processing for subject {x}")
        
        except Exception as e:
            print(f"Error processing subject {x}: {e}")
            emergency_file = os.path.join(output_dir, f"SlideAcc_subj{x}_emergency.pkl")
            with open(emergency_file, 'wb') as f:
                pickle.dump({'SlideAcc': SlideAcc, 'SubNum': x,
                              'subject_acc_partial': subject_acc_partial,
                              'processed_voxels': processed_voxels}, f)


    print("\nCreating threshold maps")

    #Identify subjects with valid data
    valid_subjects = ~np.all(np.isnan(SlideAcc), axis=1)

    if np.any(valid_subjects):
        avg_acc = np.nanmean(SlideAcc[valid_subjects, :], axis=0)
        acc_map = avg_acc.reshape((53, 63, 46))
        print(f"Averaged across {np.sum(valid_subjects)} subjects with valid data")
    else:
        acc_map = SlideAcc[NUM_SUBJECTS - 1, :].reshape((53, 63, 46))
        print(f"Warning: No valid subjects for averaging. Using only subject {NUM_SUBJECTS}")

    #Save final results
    final_results_pkl = os.path.join(output_dir, "SlideAcc_final.pkl")
    with open(final_results_pkl, 'wb') as f:
        pickle.dump({'SlideAcc': SlideAcc, 'acc_map': acc_map}, f)

    final_results_mat = os.path.join(output_dir, "SlideAcc_final.mat")
    sio.savemat(final_results_mat, {'SlideAcc': SlideAcc, 'acc_map': acc_map})

    #Derived maps
    acc_map_50 = acc_map - 50

    #No threshold maps
    save_brain_map(acc_map, os.path.join(output_dir, "spotlight_no_threshold"))
    save_brain_map(acc_map_50, os.path.join(output_dir, "spotlight_no_threshold_50"))

    #52% threshold map
    thresh_52_map = acc_map.copy()
    thresh_52_map[thresh_52_map < 52] = 0
    save_brain_map(thresh_52_map, os.path.join(output_dir, "spotlight_thresh_52"))

    #55% threshold map
    thresh_55_map = acc_map.copy()
    thresh_55_map[thresh_55_map < 55] = 0
    save_brain_map(thresh_55_map, os.path.join(output_dir, "spotlight_thresh_55"))

    # FDR threshold map 
    avg_acc_flat = acc_map.flatten()
    n_trials = 52  # number of trials per voxel evaluation 

    p_values = np.ones_like(avg_acc_flat, dtype=float)
    is_valid = ~np.isnan(avg_acc_flat)
    above_chance = avg_acc_flat > 50

    # Z-score calculation 
    z_scores = (avg_acc_flat[above_chance] - 50) / (0.5 * 100 / np.sqrt(n_trials))

    # Survival function gives 1 - CDF, matching MATLAB's (1 - normcdf)
    p_values[above_chance] = norm.sf(z_scores)

    # Apply FDR correction
    _, fdr_mask = fdrcorrection(p_values[is_valid], alpha=0.05)

    # Expand mask to full voxel space
    full_mask = np.zeros_like(is_valid, dtype=bool)
    full_mask[is_valid] = fdr_mask

    print(f"FDR: {np.sum(full_mask)} voxels passed correction")

    # Create FDR-thresholded map
    fdr_map = acc_map.copy()
    fdr_map[~full_mask.reshape((53, 63, 46))] = 0
    save_brain_map(fdr_map, os.path.join(output_dir, "spotlight_fdr"))

    print("All threshold maps created successfully")


    # Cleanup: delete all subject checkpoints for this task
    for subj_id in range(1, NUM_SUBJECTS + 1):
        checkpoint_file = os.path.join(output_dir, f"SlideAcc_subj{subj_id}_checkpoint.pkl")
        try:
            os.remove(checkpoint_file)
        except FileNotFoundError:
            pass
    print(f"All checkpoints deleted for task {task}")





    


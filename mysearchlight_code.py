import os
import numpy as np
import nibabel as nib
from sklearn.svm import SVC
from sklearn.model_selection import StratifiedKFold
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import accuracy_score
from nilearn.image import load_img, new_img_like, mean_img
from nilearn.decoding import SearchLight
from statsmodels.stats.multitest import fdrcorrection
import warnings
warnings.filterwarnings("ignore")

# ------------------------------------------------------------
# 🔶 CONFIGURATION
# ------------------------------------------------------------
data_dir = '/path/to/data_dir'  # e.g., "/Users/you/data/emotion_betas/"
mask_path = '/path/to/brain_mask.nii.gz'
output_dir = '/path/to/output_dir'
os.makedirs(output_dir, exist_ok=True)

subjects = sorted([s for s in os.listdir(data_dir) if s.startswith('sub')])
conditions = ['pleasant', 'neutral']  # Adjust for other contrasts
radius_mm = 6
n_jobs = 4
n_splits = 5
n_repeats = 10

# ------------------------------------------------------------
# 🔶 CLASSIFIER & SCORER
# ------------------------------------------------------------
clf = SVC(kernel='linear', C=1)
cv = StratifiedKFold(n_splits=n_splits, shuffle=True, random_state=42)

def custom_scorer(X, y, mask_index):
    accuracies = []
    if np.any(np.isnan(X)):
        return 0.5
    for _ in range(n_repeats):
        for train_idx, test_idx in cv.split(X, y):
            X_train, X_test = X[train_idx], X[test_idx]
            y_train, y_test = y[train_idx], y[test_idx]
            scaler = StandardScaler()
            X_train = scaler.fit_transform(X_train)
            X_test = scaler.transform(X_test)
            try:
                clf.fit(X_train, y_train)
                y_pred = clf.predict(X_test)
                accuracies.append(accuracy_score(y_test, y_pred))
            except:
                accuracies.append(0.5)
    return np.mean(accuracies)

# ------------------------------------------------------------
# 🔶 SEARCHLIGHT DECODING
# ------------------------------------------------------------
subject_maps = []
mask_img = load_img(mask_path)

for subject in subjects:
    print(f"\n▶ Processing {subject}")
    sub_dir = os.path.join(data_dir, subject)
    beta_imgs = []
    labels = []

    for cond_idx, cond in enumerate(conditions):
        cond_path = os.path.join(sub_dir, cond)
        beta_files = sorted([os.path.join(cond_path, f)
                             for f in os.listdir(cond_path) if f.endswith('.nii')])
        for f in beta_files:
            beta_imgs.append(load_img(f))
            labels.append(cond_idx)

    if len(beta_imgs) < 10:
        print(f"Skipping {subject} — not enough trials")
        continue

    beta_4d = nib.concat_images(beta_imgs)
    labels = np.array(labels)

    searchlight = SearchLight(
        mask_img=mask_img,
        radius=radius_mm,
        estimator=custom_scorer,
        n_jobs=n_jobs,
        verbose=1
    )

    searchlight.fit(beta_4d, labels)
    score_map = searchlight.scores_

    score_img = new_img_like(mask_img, score_map)
    out_file = os.path.join(output_dir, f'{subject}_searchlight_accuracy.nii.gz')
    score_img.to_filename(out_file)
    print(f"✅ Saved: {out_file}")
    subject_maps.append(score_img)

# ------------------------------------------------------------
# 🔶 GROUP-LEVEL AVERAGING
# ------------------------------------------------------------
if subject_maps:
    group_mean_img = mean_img(subject_maps)
    group_path = os.path.join(output_dir, 'group_average_accuracy.nii.gz')
    group_mean_img.to_filename(group_path)
    print(f"\n✅ Group average saved to: {group_path}")

    # ------------------------------------------------------------
    # 🔶 FDR THRESHOLDING
    # ------------------------------------------------------------
    def threshold_fdr(img, alpha=0.05):
        data = img.get_fdata()
        pvals = 1 - data
        flat = pvals[~np.isnan(pvals)]
        rejected, corrected = fdrcorrection(flat, alpha=alpha)
        threshold = np.max(flat[rejected]) if np.any(rejected) else 1.0
        print(f"FDR threshold: accuracy > {1 - threshold:.3f}")
        thresholded_data = np.where(data > (1 - threshold), data, 0)
        return new_img_like(img, thresholded_data)

    fdr_img = threshold_fdr(group_mean_img, alpha=0.05)
    fdr_path = os.path.join(output_dir, 'group_accuracy_FDR_thresholded.nii.gz')
    fdr_img.to_filename(fdr_path)
    print(f"✅ FDR-corrected map saved to: {fdr_path}")
else:
    print("❌ No subject maps to average.")

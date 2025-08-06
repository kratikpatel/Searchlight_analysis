mainpath = 'N:\Experimental_Data\Ke Bo\Project_IAPS\fMRI\code\fMRI\FMRIPreprocess_All\Beta_Leaveoneout';
pl_nt_output_dir = 'N:\Experimental_Data\Max Lobel\IAPS\fMRI Analysis\Decoding Analysis\Spotlight Analysis\Beta_LeaveOneOut\PleasantNeutral';
up_nt_output_dir = 'N:\Experimental_Data\Max Lobel\IAPS\fMRI Analysis\Decoding Analysis\Spotlight Analysis\Beta_LeaveOneOut\UnpleasantNeutral';

% Parameters
ROI_radius = 6;
NUM_OUTER_REPEATS = 10;
MAX_WORKERS = 20;
NUM_SUBJECTS = 20;

% Create output directories if they don't exist
if ~exist(pl_nt_output_dir, 'dir')
    mkdir(pl_nt_output_dir);
    fprintf('Created output directory: %s\n', pl_nt_output_dir);
end

if ~exist(up_nt_output_dir, 'dir')
    mkdir(up_nt_output_dir);
    fprintf('Created output directory: %s\n', up_nt_output_dir);
end

decode_tasks = ["Pl_vs_Nt", "Up_vs_Nt"];
for decode_task = decode_tasks
    if decode_task == "Pl_vs_Nt"
        output_dir = pl_nt_output_dir;
    else
        output_dir = up_nt_output_dir;
    end

    % Create a directory for individual subject brain maps
    subject_maps_dir = fullfile(output_dir, 'Individual Subject Maps');
    if ~exist(subject_maps_dir, 'dir')
        mkdir(subject_maps_dir);
        fprintf('Created directory for individual subject brain maps: %s\n', subject_maps_dir);
    else 
        fprintf('The directory already exists.')
    end

    % File to save full results
    full_results_file = fullfile(output_dir, 'SlideAcc_full_results.mat');

    % Check for existing results to resume from
    if exist(full_results_file, 'file')
        fprintf('Found existing results file. Loading to resume processing...\n');
        load(full_results_file, 'SlideAcc', 'last_completed_subject');
        start_subject = last_completed_subject + 1;
        fprintf('Resuming from subject %d\n', start_subject);
    else
        SlideAcc = nan(NUM_SUBJECTS, 53*63*46); % Adjust assuming 20 subjects
        last_completed_subject = 1;  % Start with subject 1
        start_subject = 1;
    end

    % Process subjects sequentially, but parallelize across voxels
    for SubNum = start_subject:NUM_SUBJECTS
        try
            fprintf('\n==== Processing subject %d for task %s ====\n', SubNum, decode_task);

            % Try to load subject data based on the decode task
            try
                if decode_task == "Pl_vs_Nt"
                    task_file_1 = fullfile(mainpath, sprintf('Pl%d.mat', SubNum));
                    Task1 = load(task_file_1, 'Pl');
                    Task1 = Task1.Pl;
                else
                    task_file_1 = fullfile(mainpath, sprintf('Up%d.mat', SubNum));
                    Task1 = load(task_file_1, 'Up');
                    Task1 = Task1.Up;
                end
                task_file_2 = fullfile(mainpath, sprintf('Nt%d.mat', SubNum));
                Task2 = load(task_file_2, 'Nt');
                Task2 = Task2.Nt;

                if ~exist(task_file_1, 'file')
                    fprintf('Warning: %s file for subject %d not found: %s\n', decode_task, SubNum, task_file_1);
                    continue;
                end
                if ~exist(task_file_2, 'file')
                    fprintf('Warning: Nt file for subject %d not found: %s\n', SubNum, task_file_2);
                    continue;
                end

                fprintf('Data loaded successfully for subject %d\n', SubNum);
            catch load_error
                fprintf('Error loading data for subject %d: %s\n', SubNum, load_error.message);
                continue;
            end

            % Find non-NaN indices
            Index = find(~isnan(Task2(:,1)));
            total_voxels = length(Index);
            fprintf('Processing %d voxels using optimized cross-validation\n', total_voxels);

            % Initialize parallel pool
            ensure_parallel_pool(MAX_WORKERS); % Called multiple times, can be avoided 

            % Checkpoint file - check if exists to resume from
            checkpoint_file = fullfile(output_dir, sprintf('SlideAcc_subj%d_checkpoint.mat', SubNum));
            if exist(checkpoint_file, 'file')
                load(checkpoint_file, 'processed_voxels', 'subject_acc_partial');
                fprintf('Found checkpoint. %d voxels already processed for subject %d\n', sum(processed_voxels), SubNum);
            else
                processed_voxels = false(1, total_voxels);
                subject_acc_partial = nan(1, 53*63*46);
            end

            % Calculate remaining voxels to process
            voxels_to_process = find(~processed_voxels);
            num_remaining = length(voxels_to_process);
            fprintf('Processing %d remaining voxels for subject %d\n', num_remaining, SubNum);

            % Process voxels in parallel
            % Divide into batches to save progress periodically
            batch_size = 1000;
            num_batches = ceil(num_remaining / batch_size);

            % Precompute ROI offsets % This could have been written well outside the loop since ROI offset radius is constant
            voxel_offset = ceil(ROI_radius/3);
            [offset_x, offset_y, offset_z] = meshgrid(-voxel_offset:voxel_offset, -voxel_offset:voxel_offset, -voxel_offset:voxel_offset);
            offset_x = offset_x(:); offset_y = offset_y(:); offset_z = offset_z(:);
            offset_dist = sqrt(offset_x.^2 + offset_y.^2 + offset_z.^2) * 3;
            valid_offsets = offset_dist <= ROI_radius;
            offset_x = offset_x(valid_offsets);
            offset_y = offset_y(valid_offsets);
            offset_z = offset_z(valid_offsets);

            % Process each batch with automatic pool recovery
            batch = 1;
            while batch <= num_batches
                start_idx = (batch-1)*batch_size + 1;
                end_idx = min(batch*batch_size, num_remaining);
                fprintf('Processing batch %d/%d (voxels %d to %d) for subject %d\n', batch, num_batches, start_idx, end_idx, SubNum);

                current_batch = voxels_to_process(start_idx:end_idx);
                batch_results = nan(1, length(current_batch));

                try
                    % Ensure pool is available before each batch
                    ensure_parallel_pool(MAX_WORKERS);

                    % Process the batch in parallel
                    parfor i = 1:length(current_batch)
                        Voxel = current_batch(i);

                        try
                            % Get voxel coordinates
                            [x, y, z] = ind2sub([53, 63, 46], Index(Voxel));
                            center = [x, y, z];

                            % Create mask using precomputed offsets
                            mask = zeros(53, 63, 46);
                            roi_x = center(1) + offset_x;
                            roi_y = center(2) + offset_y;
                            roi_z = center(3) + offset_z;

                            % Filter out invalid coordinates
                            valid = roi_x > 0 & roi_x <= 53 & ...
                                    roi_y > 0 & roi_y <= 63 & ...
                                    roi_z > 0 & roi_z <= 46;
                            roi_x = roi_x(valid);
                            roi_y = roi_y(valid);
                            roi_z = roi_z(valid);

                            % Create mask
                            for k = 1:length(roi_x)
                                mask(roi_x(k), roi_y(k), roi_z(k)) = 1;
                            end

                            mask_index = find(mask);
                            mask_index(mask_index > 153594) = [];

                            % Extract data for current spotlight
                            Ntm = Task2(mask_index,:);
                            Upm = Task1(mask_index,:);

                            % Remove NaN values
                            Ntr = Ntm(~isnan(Ntm(:,1)),:)';
                            Upr = Upm(~isnan(Upm(:,1)),:)';

                            % Check if enough data is available
                            if size(Ntr, 1) < 5 || size(Upr, 1) < 5
                                continue;
                            end

                            % Use all data
                            CombinedData = cat(1, Upr, Ntr);
                            ZScoredData = zscore(CombinedData, 0, 2);

                            % Create labels (-1 for Task1, 1 for Nt)
                            Labels = [-ones(size(Upr,1),1); ones(size(Ntr,1),1)];

                            % Perform cross-validation
                            all_accuracies = zeros(NUM_OUTER_REPEATS, 1);

                            for rep = 1:NUM_OUTER_REPEATS
                                try
                                    % Set seed for reproducibility
                                    rng(rep * 1000 + SubNum * 100 + Voxel, 'twister');

                                    % Generate cross-validation indices
                                    Indices = crossvalind('Kfold', Labels, 5);

                                    % Perform 5-fold cross-validation
                                    fold_accuracies = zeros(1,5);
                                    for fold = 1:5
                                        test = (Indices == fold);
                                        train = ~test;

                                        % Check for balanced classes
                                        train_labels = Labels(train);
                                        if length(unique(train_labels)) < 2 || ...
                                           sum(train_labels == -1) < 2 || ...
                                           sum(train_labels == 1) < 2
                                            continue;
                                        end

                                        % Train and test model
                                        model = fitcsvm(double(ZScoredData(train,:)), train_labels, ...
                                            'KernelFunction', 'linear', 'BoxConstraint', 1);

                                        % Predict and calculate accuracy
                                        predicted = predict(model, double(ZScoredData(test,:)));
                                        test_labels = Labels(test);
                                        fold_accuracies(fold) = 100 * sum(predicted == test_labels) / length(test_labels);
                                    end

                                    % Average fold accuracies
                                    all_accuracies(rep) = mean(fold_accuracies);
                                catch
                                    all_accuracies(rep) = NaN;
                                end
                            end

                            % Compute final accuracy
                            valid_accuracies = all_accuracies(~isnan(all_accuracies));
                            if ~isempty(valid_accuracies)
                                batch_results(i) = mean(valid_accuracies);
                            end

                        catch voxel_err
                            % Continue to next voxel % voxel_error{i} = voxel_err.message;
                        end
                    end

                    % Batch completed successfully - update results and move to next batch
                    for i = 1:length(current_batch)
                        Voxel = current_batch(i);
                        processed_voxels(Voxel) = true;
                        if ~isnan(batch_results(i))
                            subject_acc_partial(Index(Voxel)) = batch_results(i);
                        end
                    end

                    % Save checkpoint after each successful batch
                    save(checkpoint_file, 'processed_voxels', 'subject_acc_partial', 'SubNum', '-v7.3');
                    fprintf('Saved checkpoint after batch %d for subject %d\n', batch, num_batches);

                    % Move to next batch
                    batch = batch + 1;

                catch pool_error
                    % Parallel pool crashed - attempt recovery
                    fprintf('\n*** Parallel pool crashed during batch %d: %s ***\n', batch, pool_error.message);
                    fprintf('Attempting to recover and restart the batch...\n');

                    % Close any existing problematic pool
                    try
                        if ~isempty(gcp('nocreate'))
                            delete(gcp('nocreate'));
                        end
                    catch
                        % Ignore errors when closing pool
                    end

                    % Add a small delay before restarting
                    pause(5);

                    % The batch will be retried in the next iteration without incrementing batch counter
                    fprintf('Retrying batch %d/%d for subject %d\n', batch, num_batches, SubNum);
                end
            end

            % Update SlideAcc with final results for this subject
            SlideAcc(SubNum, :) = subject_acc_partial;

            % Update the last completed subject
            last_completed_subject = SubNum;

            % Save complete results for this subject
            subject_file = fullfile(output_dir, sprintf('SlideAcc_subj%d_complete.mat', SubNum));
            save(subject_file, 'subject_acc_partial', 'SubNum', '-v7.3');

            % Update the full results file
            save(full_results_file, 'SlideAcc', 'last_completed_subject', '-v7.3');

            % Create and save brain map for this subject
            fprintf('Creating brain map for subject %d\n', SubNum);
            subject_acc_map = reshape(subject_acc_partial, [53, 63, 46]);

            % Save raw accuracy map
            subject_map_filename = fullfile(subject_maps_dir, sprintf('subject%d_accuracy', SubNum));
            save_brain_map(subject_acc_map, subject_map_filename);

            % Save accuracy map minus chance level (50%)
            subject_map_50_filename = fullfile(subject_maps_dir, sprintf('subject%d_accuracy_50', SubNum));
            save_brain_map(subject_acc_map - 50, subject_map_50_filename);

            % Save thresholded maps (>55% accuracy)
            subject_thresh_map = subject_acc_map;
            subject_thresh_map(subject_thresh_map < 55) = 0;
            subject_thresh_filename = fullfile(subject_maps_dir, sprintf('subject%d_thresh55', SubNum));
            save_brain_map(subject_thresh_map, subject_thresh_filename);

            fprintf('Completed processing for subject %d\n', SubNum);

            % Delete checkpoint file after successful completion
            if exist(checkpoint_file, 'file')
                delete(checkpoint_file);
            end

        catch subject_err
            fprintf('Error processing subject %d: %s\n', SubNum, subject_err.message);
            fprintf('Stack trace: %s\n', getReport(subject_err, 'extended'));

            % Save current progress before moving to next subject
            emergency_file = fullfile(output_dir, sprintf('SlideAcc_subj%d_emergency.mat', SubNum));
            if exist('subject_acc_partial', 'var')
                save(emergency_file, 'SlideAcc', 'SubNum', 'subject_acc_partial', 'processed_voxels', '-v7.3');
            else
                save(emergency_file, 'SlideAcc', 'SubNum', '-v7.3');
            end
            fprintf('Emergency save completed for subject %d\n', SubNum);
        end
    end

    %% Create different threshold maps
    fprintf('\n==== Creating threshold maps ====\n');

    % Calculate average across all subjects (rows) for each voxel (columns)
    valid_subjects = ~all(isnan(SlideAcc), 2);  % Find rows with valid data
    if any(valid_subjects)
        avg_acc = nanmean(SlideAcc(valid_subjects,:), 1);  % Average across valid subjects
        acc_map = reshape(avg_acc, [53, 63, 46]);
        fprintf('Averaged across %d subjects with valid data\n', sum(valid_subjects));
    else
        % Fallback to using only subject 19 (row 18) if no valid averages
        acc_map = reshape(SlideAcc(NUM_SUBJECTS,:), [53, 63, 46]);
        fprintf('Warning: No valid subjects for averaging. Using only subject %d.\n', NUM_SUBJECTS);
    end

    % Save the final results
    save(fullfile(output_dir, 'SlideAcc_final.mat'), 'SlideAcc', 'acc_map', '-v7.3');

    % Add chance level line (50%) to accuracy maps for easier interpretation
    acc_map_50 = acc_map - 50;  % Center around chance level

    try
        % 1. No threshold map
        save_brain_map(acc_map, fullfile(output_dir, 'spotlight_no_threshold'));
        save_brain_map(acc_map_50, fullfile(output_dir, 'spotlight_no_threshold_50'));

        % 2. 0.52 threshold map (2% above chance)
        thresh_52_map = acc_map;
        thresh_52_map(thresh_52_map < 52) = 0;
        save_brain_map(thresh_52_map, fullfile(output_dir, 'spotlight_thresh_52'));

        % 3. 0.55 threshold map (5% above chance)
        thresh_55_map = acc_map;
        thresh_55_map(thresh_55_map < 55) = 0;
        save_brain_map(thresh_55_map, fullfile(output_dir, 'spotlight_thresh_55'));

        % 4. FDR threshold map
        [fdr_mask, crit_p] = fdr_threshold(avg_acc, 0.05);
        fprintf('FDR critical p-value: %.4f\n', crit_p);
        fdr_map = acc_map;
        fdr_map(reshape(~fdr_mask, size(fdr_map))) = 0;
        save_brain_map(fdr_map, fullfile(output_dir, 'spotlight_fdr'));

        fprintf('All threshold maps created successfully\n');
    catch map_err
        fprintf('Error creating threshold maps: %s\n', map_err.message);
    end
end

%% Helper Functions

function ensure_parallel_pool(max_workers)
    % Function to ensure a parallel pool is running
    if isempty(gcp('nocreate'))
        num_workers = min(feature('numcores'), max_workers);
        fprintf('Starting new parallel pool with up to %d workers\n', num_workers);
        parpool('local', num_workers);
    else
        fprintf('Using existing parallel pool with %d workers\n', gcp('nocreate').NumWorkers);
    end
end

function save_brain_map(map_data, filename)
    try
        % Path to reference image and output directory specified explicitly
        reference_image_path = 'N:\Experimental_Data\Max Lobel\IAPS\fMRI Analysis\CSvCS_t_score_heatmap.img';
        output_directory = fileparts(filename);  % Output directory is the directory part of filename

        % Call ConvertMat2Img with these paths and the map data
        ConvertMat2Img(reference_image_path, map_data, output_directory, filename);
        fprintf('Successfully saved brain map: %s\n', filename);
    catch save_error
        fprintf('Error saving brain map %s: %s\n', filename, save_error.message);
    end
end

function [mask, crit_p] = fdr_threshold(data, q)
    % Simple implementation of FDR correction
    % data: vector of p-values or accuracy values
    % q: desired false discovery rate (e.g., 0.05)
    % Returns: mask of significant values and the critical p-value
    
    % For accuracy values, convert to p-values
    p_values = nan(size(data));
    is_valid = ~isnan(data);
    
    if mean(data(is_valid), 'omitnan') > 1  % values are likely percentages
        % Convert accuracy to p-value using binomial test
        % Higher accuracy = lower p-value
        for i = 1:length(data)
            if is_valid(i)
                if data(i) <= 50  % at or below chance
                    p_values(i) = 0.5;  % no evidence against chance
                else
                    % Rough approximation: the higher above chance, the lower the p-value
                    z_score = (data(i) - 50) / (0.5 * 100 / sqrt(52));
                    p_values(i) = 1 - normcdf(z_score);
                end
            end
        end
    else
        % Already p-values
        p_values = data;
    end
    
    % Extract valid p-values
    valid_p = p_values(is_valid);
    
    % Sort p-values
    [sorted_p, sort_idx] = sort(valid_p);
    
    % Get the number of tests
    m = length(sorted_p);
    
    % Calculate critical values
    thresh = (1:m)' * q / m;
    
    % Find highest p-value that is below the threshold
    is_below = sorted_p <= thresh;
    if any(is_below)
        max_idx = find(is_below, 1, 'last');
        crit_p = sorted_p(max_idx);
    else
        crit_p = 0;  % No values pass FDR
    end
    
    % Create mask
    mask = false(size(data));
    mask(is_valid) = p_values(is_valid) <= crit_p;
end
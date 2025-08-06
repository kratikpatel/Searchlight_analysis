function ConvertMat2Img2(ref_img_path, mat_file, img_savepath, img_savefilename)
    % Ensure ref_img_path is a valid string
    if iscell(ref_img_path)
        ref_img_path = ref_img_path{1}; % Convert cell to string if necessary
    elseif ~ischar(ref_img_path) && ~isstring(ref_img_path)
        error('ConvertMat2Img2:InvalidInput', 'Reference image path must be a string.');
    end
    ref_img_path = char(ref_img_path); % Force to character array for compatibility

    % Check if the reference image file exists
    if ~exist(ref_img_path, 'file')
        error('ConvertMat2Img2:FileNotFound', 'Reference image file does not exist: %s', ref_img_path);
    end

    % Load SPM volume information
    try
        v_ref = spm_vol(ref_img_path);
    catch ME
        error('ConvertMat2Img2:SPMLoadError', 'Failed to load reference image using SPM: %s', ME.message);
    end

    [ref_img_data, ~] = spm_read_vols(v_ref);
    ref_dim = size(ref_img_data);

    % Define output directory
    output_dir = img_savepath;
    if ~exist(output_dir, 'dir')
        mkdir(output_dir); % Create directory if it doesn't exist
    end

    % Get reference image path details
    [path, fname, ~] = fileparts(ref_img_path);
    
    % Ensure .hdr and .img files exist
    ref_hdr = fullfile(path, [fname '.hdr']);
    ref_img_path = fullfile(path, [fname '.img']);

    if ~exist(ref_hdr, 'file')
        error('ConvertMat2Img2:HeaderNotFound', 'Header file does not exist: %s', ref_hdr);
    end
    if ~exist(ref_img_path, 'file')
        error('ConvertMat2Img2:ImageNotFound', 'Image file does not exist: %s', ref_img_path);
    end

    % Read reference header
    fid = fopen(ref_hdr, 'rb');
    ref_hdr_info = fread(fid, 'uint16');
    fclose(fid);

    % Read reference image data
    fid = fopen(ref_img_path, 'rb');
    ref_img_info = fread(fid, 'float32');
    fclose(fid);

    % Define output file names
    hdr_roi_fileout = fullfile(output_dir, [img_savefilename, '.hdr']);
    img_roi_fileout = fullfile(output_dir, [img_savefilename, '.img']);

    % Write header file
    fid = fopen(hdr_roi_fileout, 'wb');
    fwrite(fid, ref_hdr_info, 'uint16');
    fclose(fid);

    % Convert MATLAB matrix to SPM format
    num = 1;
    for i = 1:ref_dim(3)
        for j = 1:ref_dim(2)
            for k = 1:ref_dim(1)
                ref_img_info(num) = mat_file(k, j, i);
                num = num + 1;
            end
        end
    end

    % Write image file
    fid = fopen(img_roi_fileout, 'wb');
    fwrite(fid, ref_img_info, 'float32');
    fclose(fid);

    fprintf('Image saved successfully: %s\n', img_roi_fileout);
end

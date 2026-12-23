% ========= 批量滑窗切图：从整幅 Sentinel-1 SLC 大图自动生成训练数据 =========
% 复用 read_slc.m 的 TIFF 读取逻辑（Tiff 对象取 strip 偏移 + fread 读原始字节）
% SLC 为 complex int16 TIFF: 每像素 4 字节 = [real_int16, imag_int16] (小端)
%
% 处理方式:
%   1) 以 patchSize 行块为单位流式读取(避免一次性载入整幅 39k x 20k 复数)
%   2) 每读入一个行块, 遍历所有列起点, 切出 patchSize x patchSize 复数块
%   3) 一次性预分配 [N, patchSize, patchSize] 复数变量到 v7.3 (HDF5) MAT 文件,
%      再按块填入固定位置, 全程不做动态追加(避免 Cannot grow variable)
%
% Python 端读取（h5py 分块读取，MATLAB 维度在 HDF5 中是反序且复数为复合类型）:
%   import h5py, numpy as np
%   f = h5py.File('SLC_Patches_Dataset.mat', 'r')
%   d = f['AllPatches']                      # shape = (256, 256, N), 复合类型(real, imag)
%   for i0 in range(0, d.shape[2], 500):     # 分块读取，不会一次性占满内存
%       blk = d[:, :, i0:i0+500]
%       z = (blk['real'] + 1j * blk['imag']).transpose(2, 0, 1)   # -> (n, 256, 256)
%   f.close()

clear; clc;

%% ===== 1. 参数设置 =====
scriptDir = fileparts(mfilename('fullpath'));
workspaceRoot = fullfile(scriptDir, '..', '..');
slc_dir = getenv('SAR_SLC_SAFE');
if isempty(slc_dir)
    slc_dir = fullfile(workspaceRoot, 'S1A_S2_SLC__1SDV_20250303T140022_20250303T140047_058141_072E7E_5C22.SAFE');
end
outDir = fullfile(scriptDir, '输出');
if ~exist(outDir, 'dir'), mkdir(outDir); end

patchSize     = 256;                     % 窗口大小 (Patch Size)
stride        = 128;                     % 步长 (Stride), 50% 重叠
outputFile    = fullfile(outDir, 'SLC_Patches_Dataset.mat');   % 输出文件
patchesPerChunk = 200;                   % 每批写入磁盘的 patch 数(控制内存/IO)
maxPatches    = 8000;                    % 最多保存 patch 数, Inf 表示不限制
confirmBeforeRun = true;                 % 正式切图前是否需要手动确认

% 处理范围(像素索引), 留空则默认整幅: 1:nRows / 1:nCols
% 顶部城市/地形区域: 行 8000..20000, 列 5000..17000
% 该范围可切出 92 x 92 = 8464 个 patch, 会被 maxPatches=8000 截断
rowRange = 8000:20000;
colRange = 5000:17000;

%% ===== 2. 定位 TIFF 与 XML =====
d = dir(fullfile(slc_dir, 'measurement', '*.tiff'));
if isempty(d)
    d = dir(fullfile(slc_dir, '**', '*.tiff'));
end
if isempty(d)
    error('未找到 .tiff 文件，请检查 slc_dir 路径是否正确！');
end
slc_file = fullfile(d(1).folder, d(1).name);
[~, base] = fileparts(slc_file);
xml_file = fullfile(slc_dir, 'annotation', [base '.xml']);
fprintf('正在处理文件: %s\n', base);

nRows = 39297;
nCols = 20104;
if isfile(xml_file)
    try
        xml_doc = xmlread(xml_file);
        nRows = str2double(xml_doc.getElementsByTagName('numberOfLines').item(0).getTextContent());
        nCols = str2double(xml_doc.getElementsByTagName('numberOfSamples').item(0).getTextContent());
    catch
        warning('从 XML 读取尺寸失败，已使用默认尺寸 %d x %d。', nRows, nCols);
    end
else
    warning('未找到 XML 注释文件，使用默认尺寸 %d x %d。', nRows, nCols);
end
fprintf('图像真实尺寸: %d 行(方位) x %d 列(距离)\n', nRows, nCols);

%% ===== 3. 解析处理范围 =====
if isempty(rowRange)
    rowRange = [1, nRows];
else
    rowRange = [min(rowRange), max(rowRange)];
end
if isempty(colRange)
    colRange = [1, nCols];
else
    colRange = [min(colRange), max(colRange)];
end
rowRange = [max(1, rowRange(1)), min(nRows, rowRange(2))];
colRange = [max(1, colRange(1)), min(nCols, colRange(2))];

if patchSize > (rowRange(2) - rowRange(1) + 1) || patchSize > (colRange(2) - colRange(1) + 1)
    error(['处理范围小于窗口大小: rowRange=%d..%d, colRange=%d..%d, patchSize=%d。' ...
        '请把范围设为至少 %d 行 x %d 列。'], ...
        rowRange(1), rowRange(2), colRange(1), colRange(2), patchSize, patchSize, patchSize);
end
fprintf('处理范围: 行 %d..%d, 列 %d..%d\n', rowRange(1), rowRange(2), colRange(1), colRange(2));

%% ===== 4. 计算滑窗起点 =====
rowStarts = rowRange(1):stride:(rowRange(2) - patchSize + 1);
colStarts = colRange(1):stride:(colRange(2) - patchSize + 1);
nRowBlocks = numel(rowStarts);
nColBlocks = numel(colStarts);
nTotalAll   = nRowBlocks * nColBlocks;
nTotal      = min(nTotalAll, maxPatches);

estGB = nTotal * patchSize * patchSize * 8 / 1024^3;   % complex single = 8 字节/像素

%% ===== 5. 执行前预览与确认 =====
fprintf('\n================ 执行前预览 ================\n');
fprintf('窗口大小/步长   : %d / %d\n', patchSize, stride);
fprintf('行块 x 列块     : %d x %d\n', nRowBlocks, nColBlocks);
fprintf('理论 patch 总数 : %d\n', nTotalAll);
fprintf('实际将保存      : %d 个 (maxPatches = %s)\n', nTotal, num2str(maxPatches));
fprintf('预估文件大小    : %.2f GB (复数 single, v7.3/HDF5)\n', estGB);
fprintf('输出文件        : %s\n', outputFile);
try
    freeGB = java.io.File(outDir).getUsableSpace() / 1024^3;
    fprintf('当前磁盘可用    : %.2f GB\n', freeGB);
    if freeGB < estGB * 1.1
        warning('磁盘可用空间不足预估大小的 1.1 倍，建议调小 maxPatches 或范围。');
    end
catch
end
fprintf('============================================\n');

if confirmBeforeRun
    reply = input('确认开始切图? 输入 y 继续, 其他任意键退出: ', 's');
    if ~strcmpi(strtrim(reply), 'y')
        fprintf('已取消，未生成任何文件。\n');
        return;
    end
end

%% ===== 6. 解析 TIFF strip 信息 =====
fprintf('正在解析 TIFF strip 信息...\n');
t = Tiff(slc_file, 'r');
stripOffsets    = getTag(t, 'StripOffsets');
stripByteCounts = getTag(t, 'StripByteCounts');
close(t);
if numel(stripOffsets) < nRows
    error('strip 数(%d)少于行数(%d)，TIFF 结构异常。', numel(stripOffsets), nRows);
end
bytesPerRow = double(stripByteCounts(1));            % 每行字节数 = nCols*4
fprintf('strip 数: %d, 每行 %d 字节\n', numel(stripOffsets), bytesPerRow);

%% ===== 7. 流式读取 + 滑窗切图 + 分块写出 =====
fid = fopen(slc_file, 'r');
if fid == -1
    error('打开 SLC 文件失败！');
end
cleanupObj = onCleanup(@() fclose(fid));

% 删除旧文件, 避免 v7.3 追加写入残留数据
if isfile(outputFile)
    delete(outputFile);
end
mobj = matfile(outputFile, 'Writable', true);

% 一次性预分配: 变量尺寸固定, 后续只往里面填数据, 不做动态追加(避免 Cannot grow variable)
% 预分配瞬时内存峰值约为 2 倍数据量(real 临时数组 + complex 数组), 默认 8000 个 patch 约 7.8 GB,
% 写入 MAT 文件后即释放, 之后循环中只需约 150 MB(行块 + 写缓冲)
if nTotal * patchSize * patchSize * 8 / 1024^3 > 8
    warning('预分配内存峰值可能超过 8 GB, 若内存不足请先调小 maxPatches 或处理范围。');
end
fprintf('正在预分配 AllPatches (%d x %d x %d complex single, 约 %.2f GB)...\n', ...
    nTotal, patchSize, patchSize, estGB);
mobj.AllPatches = complex(single(zeros(nTotal, patchSize, patchSize)));
fprintf('预分配完成，开始切图。\n');

buf = complex(zeros(patchesPerChunk, patchSize, patchSize, 'single'));  % 写缓冲
bufFill = 0;      % 缓冲区已填数量
count   = 0;      % 已写出总数
block   = complex(zeros(patchSize, colRange(2), 'single'));   % 当前行块

tstart = tic;
for rb = 1:nRowBlocks
    if count >= maxPatches
        break;
    end

    %% 7.1 读取一个行块 (patchSize 行, 只读到 colRange(2) 列)
    r0 = rowStarts(rb);
    for k = 0:patchSize-1
        r = r0 + k;
        fseek(fid, double(stripOffsets(r)), 'bof');
        row_bytes = fread(fid, bytesPerRow, 'uint8=>uint8');
        row_i16   = typecast(row_bytes, 'int16');        % 交错: real, imag, real, imag, ...
        block(k + 1, :) = complex(row_i16(1:2:2*colRange(2) - 1), ...
                                  row_i16(2:2:2*colRange(2)));
    end

    %% 7.2 遍历列起点, 切出 patch
    for cb = 1:nColBlocks
        if count >= maxPatches
            break;
        end
        c0 = colStarts(cb);
        bufFill = bufFill + 1;
        buf(bufFill, :, :) = block(:, c0:c0 + patchSize - 1);
        count = count + 1;

        %% 7.3 缓冲区满则写入磁盘(写入已预分配的固定位置, 不改变变量尺寸)
        if bufFill == patchesPerChunk || count >= maxPatches
            mobj.AllPatches(count - bufFill + 1:count, :, :) = buf(1:bufFill, :, :);
            bufFill = 0;
        end
    end

    %% 7.4 进度提示
    if mod(rb, 5) == 0 || rb == nRowBlocks
        fprintf('Processing: %d / %d 行块, 已切出 %d 个 patch, 用时 %.1f s\n', ...
            rb, nRowBlocks, count, toc(tstart));
    end
end

% 冲刷剩余缓冲
if bufFill > 0
    mobj.AllPatches(count - bufFill + 1:count, :, :) = buf(1:bufFill, :, :);
end

%% ===== 8. 保存参数与索引信息 =====
mobj.patchSize  = patchSize;
mobj.stride     = stride;
mobj.nPatches   = count;
mobj.nRows      = nRows;
mobj.nCols      = nCols;
mobj.rowRange   = rowRange;
mobj.colRange   = colRange;
mobj.rowStarts  = rowStarts;
mobj.colStarts  = colStarts;
mobj.sourceFile = base;
mobj.dataType   = 'complex single, 尺寸 [N, patchSize, patchSize]';

%% ===== 9. 写回校验(供 Python 读取前自检) =====
sz = size(mobj, 'AllPatches');
chk = mobj.AllPatches(1, :, :);
fprintf('\n==== 写出校验 ====\n');
fprintf('AllPatches 尺寸 : %s\n', mat2str(sz));
fprintf('复数字段        : %s\n', class(chk));
fprintf('文件大小        : %.2f GB\n', dir(outputFile).bytes / 1024^3);
fprintf('完成: 共保存 %d 个 %dx%d 复数 patch -> %s (用时 %.1f s)\n', ...
    count, patchSize, patchSize, outputFile, toc(tstart));
fprintf('Python 端请用 h5py 分块读取, 维度顺序为 (patchSize, patchSize, N)\n');

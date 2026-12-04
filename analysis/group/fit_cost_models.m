function fit_cost_models(manifest, mask, output, selection)
% Independent two-sample SPM25 models for pooled and cohort-specific contrasts.
% The TSV has columns image, cohort (HC1/2 or MDD1..4), age, sex, dataset.
if nargin < 4, selection = "all"; end
manifest = char(java.io.File(manifest).getCanonicalPath());
mask = char(java.io.File(mask).getCanonicalPath());
output = char(java.io.File(output).getCanonicalPath());
T = readtable(manifest, 'FileType','text', 'Delimiter','\t', 'TextType','string');
required = {'image','cohort','age','sex','dataset'};
assert(all(ismember(required,T.Properties.VariableNames)), 'Missing manifest columns.');
assert(~any(any(ismissing(T(:,required)))), 'Missing manifest values.');
assert(isnumeric(T.age) && all(isfinite(T.age)) && all(ismember(T.sex,[0,1])), 'Invalid age or sex.');
assert(all(ismember(T.cohort,["HC1","HC2","MDD1","MDD2","MDD3","MDD4"])), 'Unknown cohort.');
spm('Defaults','fMRI');
spm_jobman('initcfg');
template = spm_vol(mask);
assert(isscalar(template), 'Use a 3-D mask.');
for j = 1:height(T)
    f = java.io.File(char(T.image(j)));
    if ~f.isAbsolute(), f = java.io.File(fileparts(manifest),char(T.image(j))); end
    T.image(j) = string(char(f.getCanonicalPath()));
    vol = spm_vol(char(T.image(j)));
    assert(isscalar(vol) && isequal(vol.dim,template.dim) && ...
        max(abs(vol.mat(:)-template.mat(:))) < 1e-5, 'Cost image grid mismatch.');
end
assert(numel(unique(T.image)) == height(T), 'Duplicate image file.');
names = "pooled";
for h = 1:2
    for m = 1:4, names(end+1) = "MDD"+m+"_vs_HC"+h; end
end
if string(selection) ~= "all"
    assert(ismember(string(selection),names), 'Unknown model selection.');
    names = string(selection);
end
for name = names
    if name == "pooled"
        hc = startsWith(T.cohort,"HC"); mdd = startsWith(T.cohort,"MDD");
    else
        groups = split(name,"_vs_");
        hc = T.cohort == groups(2); mdd = T.cohort == groups(1);
    end
    assert(nnz(hc)>=2 && nnz(mdd)>=2,'Each group needs at least two records.');
    S = [T(hc,:); T(mdd,:)];
    covars = [S.age, S.sex]; labels = {'age','sex'};
    if name == "pooled"
        levels = sort(unique(string(S.dataset)));
        for k = 2:numel(levels)
            covars(:,end+1) = double(string(S.dataset) == levels(k));
            labels{end+1} = char("dataset_"+levels(k));
        end
    end
    first = startsWith(S.cohort,"HC");
    design = [double(first), double(~first), covars-mean(covars,1)];
    assert(rank(design)==size(design,2) && size(design,1)>size(design,2), ...
        'Design is rank-deficient or has no residual degrees of freedom.');
    folder = fullfile(output,char(name));
    assert(~isfolder(folder), 'Use a fresh model output directory.');
    mkdir(folder);
    fit(S,first,covars,labels,design,mask,folder);
end
end

function fit(S,first,covars,labels,design,mask,folder)
b = {};
b{1}.spm.stats.factorial_design.dir = {folder};
t2 = struct('scans1',{cellstr(S.image(first)+",1")}, 'scans2',{cellstr(S.image(~first)+",1")}, ...
    'dept',0,'variance',1,'gmsca',0,'ancova',0);
b{1}.spm.stats.factorial_design.des.t2 = t2;
for k=1:size(covars,2)
    b{1}.spm.stats.factorial_design.cov(k) = struct('c',covars(:,k), ...
        'cname',labels{k},'iCFI',1,'iCC',1);
end
b{1}.spm.stats.factorial_design.multi_cov = struct('files',{},'iCFI',{},'iCC',{});
b{1}.spm.stats.factorial_design.masking.tm.tm_none = 1;
b{1}.spm.stats.factorial_design.masking.im = 0;
b{1}.spm.stats.factorial_design.masking.em = {[mask ',1']};
b{1}.spm.stats.factorial_design.globalc.g_omit = 1;
b{1}.spm.stats.factorial_design.globalm.gmsca.gmsca_no = 1;
b{1}.spm.stats.factorial_design.globalm.glonorm = 1;
spm_jobman('run',b);
model = fullfile(folder,'SPM.mat');
s = load(model,'SPM');
assert(isequal(size(s.SPM.xX.X),size(design)) && max(abs(s.SPM.xX.X(:)-design(:)))<1e-9, ...
    'Unexpected SPM design or scan order.');
b = {};
b{1}.spm.stats.fmri_est.spmmat = {model};
b{1}.spm.stats.fmri_est.write_residuals = 1; % Fully adjusted whitened residuals for AFNI.
b{1}.spm.stats.fmri_est.method.Classical = 1;
spm_jobman('run',b);
c = [-1 1 zeros(1,size(covars,2))];
b = {};
b{1}.spm.stats.con.spmmat = {model};
b{1}.spm.stats.con.consess{1}.tcon = struct('name','HC minus MDD','weights',-c,'sessrep','none');
b{1}.spm.stats.con.consess{2}.tcon = struct('name','MDD minus HC','weights',c,'sessrep','none');
b{1}.spm.stats.con.delete = 0;
spm_jobman('run',b);
end

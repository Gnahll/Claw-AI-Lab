import { useRef, useState } from 'react';
import type { ProjectInfo, Artifact } from '../types';
import { useLocale } from '../i18n';

const STATUS_ICONS: Record<string, { color: string; icon: string }> = {
  running:     { color: '#22c55e', icon: '▶' },
  queued:      { color: '#f59e0b', icon: '⏳' },
  completed:   { color: '#3b82f6', icon: '✓' },
  engineering_complete: { color: '#22c55e', icon: '✓' },
  interrupted: { color: '#ef4444', icon: '⏸' },
  needs_revision: { color: '#f59e0b', icon: '⏸' },
  new:         { color: '#94a3b8', icon: '○' },
};

type SubmitMode = 'lab' | 'reproduce';
type ReferencePdfUpload = { name: string; contentBase64: string };
type ProjectResources = { codebases?: string; datasets?: string; checkpoints?: string; requireTraining: boolean; gpuUuid: string; optionalExperiments: string[]; runsPerCondition: number; timeBudgetHours: number; minApGain?: number; shortSteps?: number | null };

const OPTIONAL_EXPERIMENTS = [
  { key: 'ablation', zh: '消融实验', en: 'Ablation study' },
  { key: 'visualization', zh: '可视化（预测结果、特征/注意力图）', en: 'Visualization (predictions, feature/attention maps)' },
  { key: 'analysis', zh: '定性/定量分析', en: 'Qualitative / quantitative analysis' },
];

function stageName(n: number, t: (k: string) => string): string {
  const key = `stage.${n}`;
  const translated = t(key);
  return translated !== key ? translated : `S${n}`;
}

interface Props {
  projects: ProjectInfo[];
  connected: boolean;
  selectedProjectId: string | null;
  artifactsByProject: Record<string, Artifact[]>;
  discussionMode: boolean;
  onToggleDiscussion: () => void;
  onSelect: (projectId: string) => void;
  onResume: (projectId: string) => void;
  onPause: (projectId: string) => void;
  onRestart: (projectId: string) => void;
  onDelete: (projectId: string) => void;
  onUpdateShortTrainConfig?: (projectId: string, minApGain: number, shortSteps: number | null) => void;
  onQuickSubmit: (
    topic: string,
    mode: SubmitMode,
    researchAngles: string[],
    referencePapers: string,
    referenceFiles: ReferencePdfUpload[],
    paths: ProjectResources,
    researchDetails: string
  ) => void;
}

export default function ProjectPanel({ projects, connected, selectedProjectId, artifactsByProject, discussionMode, onToggleDiscussion, onSelect, onResume, onPause, onRestart, onDelete, onUpdateShortTrainConfig, onQuickSubmit }: Props) {
  const [panelOpen, setPanelOpen] = useState(true);
  const [mode, setMode] = useState<SubmitMode>('lab');
  const [topicInput, setTopicInput] = useState('');
  const [detailsInput, setDetailsInput] = useState('');
  const [anglesInput, setAnglesInput] = useState('');
  const [expandedId, setExpandedId] = useState<string | null>(null);
  const [refPapersInput, setRefPapersInput] = useState('');
  const [referenceFiles, setReferenceFiles] = useState<Array<ReferencePdfUpload & { key: string }>>([]);
  
  const [showPaths, setShowPaths] = useState(false);
  const [codebasesPath, setCodebasesPath] = useState('');
  const [datasetsPath, setDatasetsPath] = useState('');
  const [checkpointsPath, setCheckpointsPath] = useState('');
  const [requireTraining, setRequireTraining] = useState(true);
  const [gpuUuid, setGpuUuid] = useState('');
  const [optionalExperiments, setOptionalExperiments] = useState<string[]>([]);
  const [runsPerCondition, setRunsPerCondition] = useState(1);
  const [timeBudgetHours, setTimeBudgetHours] = useState(0);
  const [minApGainInput, setMinApGainInput] = useState('');
  const [shortStepsInput, setShortStepsInput] = useState('');
  const [editGainMap, setEditGainMap] = useState<Record<string, string>>({});
  const [editStepsMap, setEditStepsMap] = useState<Record<string, string>>({});
  const referenceFileInputRef = useRef<HTMLInputElement | null>(null);
  const { t, locale } = useLocale();

  const modeInfo: Record<SubmitMode, { label: string; icon: string; placeholder: string; desc: string }> = {
    lab: {
      label: t('project.mode.lab'),
      icon: '🔬',
      placeholder: t('project.placeholder.lab'),
      desc: t('project.mode.lab_desc'),
    },
    reproduce: {
      label: t('project.mode.reproduce'),
      icon: '📄',
      placeholder: t('project.placeholder.reproduce'),
      desc: t('project.mode.reproduce_desc'),
    },
  };

  const info = mode === 'lab' && !discussionMode
    ? { ...modeInfo.lab, desc: t('project.mode.lab_independent_desc') }
    : modeInfo[mode];
  const [showModeHelp, setShowModeHelp] = useState(false);

  const arrayBufferToBase64 = (buffer: ArrayBuffer) => {
    const bytes = new Uint8Array(buffer);
    const chunkSize = 0x8000;
    let binary = '';
    for (let i = 0; i < bytes.length; i += chunkSize) {
      binary += String.fromCharCode(...bytes.subarray(i, i + chunkSize));
    }
    return btoa(binary);
  };

  const pickReferenceFiles = async (e: React.ChangeEvent<HTMLInputElement>) => {
    const files = Array.from(e.target.files || []).filter((file) =>
      file.name.toLowerCase().endsWith('.pdf') || file.type === 'application/pdf'
    );
    if (files.length === 0) return;

    const uploads = await Promise.all(files.map(async (file) => ({
      key: `${file.name}:${file.size}:${file.lastModified}`,
      name: file.name,
      contentBase64: arrayBufferToBase64(await file.arrayBuffer()),
    })));

    setReferenceFiles((prev) => {
      const existing = new Set(prev.map((item) => item.key));
      return [...prev, ...uploads.filter((item) => !existing.has(item.key))];
    });
    e.target.value = '';
  };

  const removeReferenceFile = (key: string) => {
    setReferenceFiles((prev) => prev.filter((item) => item.key !== key));
  };

  const submit = () => {
    const text = topicInput.trim();
    if (!text) return;
    const angles = mode === 'lab'
      ? anglesInput.split(/[,，、;；]/).map(s => s.trim()).filter(Boolean)
      : [];
    const parsedGain = minApGainInput.trim() === '' ? 0 : Number(minApGainInput);
    const parsedSteps = shortStepsInput.trim() === '' ? null : Number(shortStepsInput);
    const paths: ProjectResources = {
      requireTraining,
      gpuUuid: gpuUuid.trim(),
      optionalExperiments,
      runsPerCondition,
      timeBudgetHours,
      minApGain: Number.isFinite(parsedGain) && parsedGain >= 0 ? parsedGain : 0,
      shortSteps: parsedSteps !== null && Number.isFinite(parsedSteps) && parsedSteps > 0 ? Math.floor(parsedSteps) : null,
    };
    if (codebasesPath.trim()) paths.codebases = codebasesPath.trim();
    if (datasetsPath.trim()) paths.datasets = datasetsPath.trim();
    if (checkpointsPath.trim()) paths.checkpoints = checkpointsPath.trim();
    onQuickSubmit(
      text,
      mode,
      angles,
      refPapersInput.trim(),
      referenceFiles.map(({ name, contentBase64 }) => ({ name, contentBase64 })),
      paths,
      detailsInput.trim(),
    );
    setTopicInput('');
    setDetailsInput('');
    setAnglesInput('');
    setRefPapersInput('');
    setReferenceFiles([]);
  };

  const onKey = (e: React.KeyboardEvent) => {
    if (e.key === 'Enter' && !e.shiftKey && !e.nativeEvent.isComposing) { e.preventDefault(); submit(); }
  };

  const sorted = [...projects].sort((a, b) => {
    const o: Record<string, number> = { running: 0, queued: 1, interrupted: 2, needs_revision: 3, new: 4, engineering_complete: 5, completed: 6 };
    return (o[a.status] ?? 5) - (o[b.status] ?? 5);
  });

  const running = projects.filter(p => p.status === 'running').length;
  const interrupted = projects.filter(p => p.status === 'interrupted').length;
  const needsRevision = projects.filter(p => p.status === 'needs_revision').length;

  const goLabel = t('project.go_submit');

  const toggleExpand = (projectId: string, e: React.MouseEvent) => {
    e.stopPropagation();
    setExpandedId(prev => prev === projectId ? null : projectId);
  };

  return (
    <div className="project-panel">
      <div className="project-panel-header" onClick={() => setPanelOpen(!panelOpen)}>
        <h3>
          <span className="panel-icon">📋</span> {t('project.title')}
          {projects.length > 0 && <span className="project-count">{projects.length}</span>}
          {running > 0 && <span className="project-count running-count">{t('project.count_running', { n: running })}</span>}
          {interrupted > 0 && <span className="project-count interrupted-count">{t('project.count_interrupted', { n: interrupted })}</span>}
          {needsRevision > 0 && <span className="project-count revision-count">{t('project.count_needs_revision', { n: needsRevision })}</span>}
        </h3>
        <span className="expand-arrow">{panelOpen ? '▾' : '▸'}</span>
      </div>

      {panelOpen && (
        <div className="project-panel-body">
          <div className="submit-section">
            <div className="mode-row">
              <div className="mode-selector">
                <button
                  className={`mode-btn ${mode === 'lab' && discussionMode ? 'active' : ''}`}
                  onClick={() => { setMode('lab'); if (!discussionMode) onToggleDiscussion(); }}
                  title={t('discussion.hint_on')}
                >
                  🔬 {t('project.mode.lab_discuss')}
                </button>
                <button
                  className={`mode-btn ${mode === 'lab' && !discussionMode ? 'active' : ''}`}
                  onClick={() => { setMode('lab'); if (discussionMode) onToggleDiscussion(); }}
                  title={t('discussion.hint_off')}
                >
                  🔬 {t('project.mode.lab_independent')}
                </button>
                <button
                  className={`mode-btn ${mode === 'reproduce' ? 'active' : ''}`}
                  onClick={() => setMode('reproduce')}
                >
                  📄 {modeInfo.reproduce.label}
                </button>
              </div>
              <div className="mode-help-wrapper">
                <button className="mode-info-btn" type="button" onClick={() => setShowModeHelp(!showModeHelp)}>?</button>
                {showModeHelp && (
                  <div className="mode-help-popup">
                    {t('project.mode.help')}
                  </div>
                )}
              </div>
            </div>

            <div className="project-input-stack">
              <label className="project-field-label" htmlFor="research-topic">{t('project.topic_label')}</label>
              <textarea
                id="research-topic"
                className="project-topic-input"
                placeholder={info.placeholder}
                value={topicInput}
                onChange={e => setTopicInput(e.target.value)}
                onKeyDown={onKey}
                rows={2}
                disabled={!connected}
              />
              <label className="project-field-label" htmlFor="research-details">{t('project.details_label')}</label>
              <textarea
                id="research-details"
                className="project-topic-input project-details-input"
                placeholder={t('project.details_placeholder')}
                value={detailsInput}
                onChange={e => setDetailsInput(e.target.value)}
                rows={5}
                disabled={!connected}
              />
              {mode === 'lab' && (
                <div className="project-angles-row">
                  <input
                    className="project-angles-input"
                    placeholder={t('project.angles_placeholder')}
                    value={anglesInput}
                    onChange={e => setAnglesInput(e.target.value)}
                    onKeyDown={onKey}
                    disabled={!connected}
                  />
                </div>
              )}
              <div className="project-ref-papers-toggle">
                <button
                  className="ref-papers-toggle-btn"
                  type="button"
                  onClick={() => setShowPaths(!showPaths)}
                >
                  {showPaths ? '▾' : '▸'} {t('paths.toggle')}
                  {(refPapersInput.trim() || referenceFiles.length > 0 || codebasesPath.trim() || datasetsPath.trim() || checkpointsPath.trim()) && (
                    <span className="ref-badge">
                      {[
                        refPapersInput.trim() || referenceFiles.length > 0 ? 'refs' : '',
                        codebasesPath,
                        datasetsPath,
                        checkpointsPath,
                      ].filter(s => s.trim()).length}
                    </span>
                  )}
                </button>
              </div>
              {showPaths && (
                <div className="paths-grid">
                  <label className="path-field">
                    <span className="path-label">{t('project.ref_papers_label')}</span>
                    <div className="path-input-with-action">
                      <input
                        className="path-input"
                        placeholder={t('project.ref_papers_placeholder')}
                        value={refPapersInput}
                        onChange={e => setRefPapersInput(e.target.value)}
                        disabled={!connected}
                      />
                      <button
                        className="path-action-btn"
                        type="button"
                        title={t('project.ref_papers_pick_pdf')}
                        onClick={() => referenceFileInputRef.current?.click()}
                        disabled={!connected}
                      >
                        +
                      </button>
                      <input
                        ref={referenceFileInputRef}
                        className="hidden-file-input"
                        type="file"
                        accept=".pdf,application/pdf"
                        multiple
                        onChange={(e) => { void pickReferenceFiles(e); }}
                        disabled={!connected}
                      />
                    </div>
                    {referenceFiles.length > 0 && (
                      <div className="selected-file-list">
                        {referenceFiles.map((file) => (
                          <span key={file.key} className="selected-file-chip">
                            <span className="selected-file-name">{file.name}</span>
                            <button
                              className="selected-file-remove"
                              type="button"
                              title={t('project.ref_papers_remove_pdf')}
                              onClick={() => removeReferenceFile(file.key)}
                            >
                              ×
                            </button>
                          </span>
                        ))}
                      </div>
                    )}
                  </label>
                  <label className="path-field">
                    <span className="path-label">{t('paths.codebases')}</span>
                    <input
                      className="path-input"
                      placeholder={t('paths.codebases_placeholder')}
                      value={codebasesPath}
                      onChange={e => setCodebasesPath(e.target.value)}
                      disabled={!connected}
                    />
                  </label>
                  <label className="path-field">
                    <span className="path-label">{t('paths.datasets')}</span>
                    <input
                      className="path-input"
                      placeholder={t('paths.datasets_placeholder')}
                      value={datasetsPath}
                      onChange={e => setDatasetsPath(e.target.value)}
                      disabled={!connected}
                    />
                  </label>
                  <label className="path-field">
                    <span className="path-label">{t('paths.checkpoints')}</span>
                    <input
                      className="path-input"
                      placeholder={t('paths.checkpoints_placeholder')}
                      value={checkpointsPath}
                      onChange={e => setCheckpointsPath(e.target.value)}
                      disabled={!connected}
                    />
                  </label>
                </div>
              )}
              <label className="path-field">
                <span className="path-label">
                  <input type="checkbox" checked={requireTraining} onChange={e => setRequireTraining(e.target.checked)} disabled={!connected} />
                  {locale === 'zh' ? '原流程必须完成真实训练（仅评估任务可取消）' : 'Require real training in this workflow (uncheck for evaluation only)'}
                </span>
              </label>
              <div className="path-field">
                <span className="path-label">{locale === 'zh' ? '可选实验（不勾选即不做）' : 'Optional experiments (unchecked = skipped)'}</span>
                {OPTIONAL_EXPERIMENTS.map(item => (
                  <label key={item.key} className="path-label">
                    <input
                      type="checkbox"
                      checked={optionalExperiments.includes(item.key)}
                      onChange={e => setOptionalExperiments(prev => e.target.checked ? [...prev, item.key] : prev.filter(k => k !== item.key))}
                      disabled={!connected}
                    />
                    {locale === 'zh' ? item.zh : item.en}
                  </label>
                ))}
              </div>
              <label className="path-field">
                <span className="path-label">{locale === 'zh' ? '每个实验条件运行次数（1 = 只跑一次，不做多种子均值±标准差）' : 'Runs per condition (1 = single run, no multi-seed mean ± std)'}</span>
                <select className="path-input" value={runsPerCondition} onChange={e => setRunsPerCondition(Number(e.target.value))} disabled={!connected}>
                  {[1, 3, 5].map(n => <option key={n} value={n}>{n}</option>)}
                </select>
              </label>
              <label className="path-field">
                <span className="path-label">{locale === 'zh' ? '实验运行时间上限（整个实验程序，含全部条件的训练和评估）' : 'Experiment time limit (whole experiment program, all conditions incl. training and evaluation)'}</span>
                <select className="path-input" value={timeBudgetHours} onChange={e => setTimeBudgetHours(Number(e.target.value))} disabled={!connected}>
                  <option value={0}>{locale === 'zh' ? '平台默认' : 'Platform default'}</option>
                  {[2, 4, 8, 12, 24, 48, 72].map(n => <option key={n} value={n}>{locale === 'zh' ? `${n} 小时` : `${n} h`}</option>)}
                </select>
              </label>
              <div className="paths-grid" style={{ marginTop: 6, marginBottom: 6 }}>
                <label className="path-field">
                  <span className="path-label">{locale === 'zh' ? '短训通过最小提升 (ΔAP %，留空/0 = 有提高即通过)' : 'Min Short-Train ΔAP (%, empty/0 = any gain > 0)'}</span>
                  <input
                    className="path-input"
                    type="number"
                    step="0.01"
                    min="0"
                    placeholder={locale === 'zh' ? '默认 > 0（有提高即通过）' : 'Default > 0 (any improvement)'}
                    value={minApGainInput}
                    onChange={e => setMinApGainInput(e.target.value)}
                    disabled={!connected}
                  />
                </label>
                <label className="path-field">
                  <span className="path-label">{locale === 'zh' ? '短训步数（留空 = 按方案默认，可自填步数）' : 'Short-Train Steps (empty = budget default)'}</span>
                  <input
                    className="path-input"
                    type="number"
                    step="50"
                    min="0"
                    placeholder={locale === 'zh' ? '如 600 / 900 / 1350' : 'e.g. 600 / 900 / 1350'}
                    value={shortStepsInput}
                    onChange={e => setShortStepsInput(e.target.value)}
                    disabled={!connected}
                  />
                </label>
              </div>
              <label className="path-field">
                <span className="path-label">{locale === 'zh' ? '已授权的 GPU UUID（多卡用英文逗号分隔，同一实验 DDP 多卡训练；留空仅用 CPU）' : 'Authorized GPU UUID(s) (comma-separated for multi-GPU DDP training of one experiment; empty = CPU only)'}</span>
                <input className="path-input" value={gpuUuid} onChange={e => setGpuUuid(e.target.value)} placeholder="GPU-xxxxxxxx-xxxx-xxxx-xxxx-xxxxxxxxxxxx,GPU-…" disabled={!connected} />
                <span className="path-label">{locale === 'zh' ? '提交即允许此任务使用所填的全部 GPU；任一张占用中都会停止，不会抢占。训练仍需有效的数据划分和完整实验方案。' : 'Submitting authorizes this task on the specified GPU; busy devices block execution. A valid data split and complete experiment plan are still required.'}</span>
              </label>
              <button
                className={`project-go-btn ${mode === 'lab' ? 'lab-mode' : 'reproduce-mode'}`}
                onClick={submit}
                disabled={!connected || !topicInput.trim()}
              >
                {goLabel}
              </button>
            </div>
          </div>

          {sorted.length > 0 && <div className="panel-divider" />}

          {sorted.length === 0 ? (
            <div className="project-empty">
              {mode === 'lab' ? t('project.empty_lab') : t('project.empty_reproduce')}
            </div>
          ) : (
            <div className="project-list-inner">
              {sorted.map(proj => {
                const cfg = STATUS_ICONS[proj.status] || STATUS_ICONS.new;
                const statusLabel = t(`project.status.${proj.status}`);
                const fs = proj.firstStage || 1;
                const completedCount = proj.lastCompletedStage >= fs ? proj.lastCompletedStage - fs + 1 : 0;
                const pct = proj.totalStages > 0
                  ? Math.round((completedCount / proj.totalStages) * 100)
                  : 0;
                const isSelected = selectedProjectId === proj.projectId;
                const isExpanded = expandedId === proj.projectId;
                const arts = artifactsByProject[proj.projectId] || [];

                return (
                  <div
                    key={proj.projectId}
                    className={`project-card project-${proj.status}${isSelected ? ' selected' : ''}${isExpanded ? ' expanded' : ''}`}
                  >
                    <div className="project-summary" onClick={(e) => { onSelect(proj.projectId); toggleExpand(proj.projectId, e); }}>
                      <span className="project-status-dot" style={{ background: cfg.color }} title={statusLabel}>{cfg.icon}</span>
                      <span className="project-summary-name" title={proj.topic || proj.projectId}>
                        {proj.topic || proj.projectId}
                      </span>
                      <span className="project-summary-progress">{pct}%</span>
                      {arts.length > 0 && <span className="project-summary-arts">📦{arts.length}</span>}
                      {proj.intervention && <span className="project-intervention-icon" title={t('project.intervention_needed')}>⚠</span>}
                      <span className={`project-expand-arrow${isExpanded ? ' open' : ''}`}>▸</span>
                    </div>

                    {/* Mini progress bar */}
                    <div className="project-mini-bar" onClick={(e) => toggleExpand(proj.projectId, e)}>
                      <div className="project-mini-fill" style={{ width: `${pct}%`, background: cfg.color }} />
                    </div>

                    {isExpanded && (
                      <div className="project-detail">
                        <div className="project-detail-meta">
                          <span className="project-id-label" title={proj.projectId}>{proj.projectId}</span>
                          <span className="project-status-badge" style={{ background: cfg.color }}>
                            {cfg.icon} {statusLabel}
                          </span>
                        </div>

                        <div className="project-detail-stage">
                          {completedCount}/{proj.totalStages} {t('project.stages_label')}
                          {proj.lastCompletedStage > 0 && (
                            <> · {stageName(proj.lastCompletedStage, t)}
                              {completedCount < proj.totalStages && (
                                <span className="project-next-stage"> → {stageName(proj.lastCompletedStage + 1, t)}</span>
                              )}
                            </>
                          )}
                        </div>

                        {proj.timestamp && (
                          <div className="project-detail-time">
                            {new Date(proj.timestamp).toLocaleString(locale === 'zh' ? 'zh-CN' : 'en-US')}
                          </div>
                        )}

                        {/* Artifacts by repo — hidden for now */}

                        {proj.intervention && (
                          <div className="project-intervention-box">
                            <div className="project-intervention-title">⚠ {t('project.intervention_needed')}</div>
                            <pre className="project-intervention-detail">{proj.intervention}</pre>
                          </div>
                        )}

                        {/* Short-train gate & steps config */}
                        <div className="paths-grid" style={{ margin: '8px 0', gap: 6 }} onClick={(e) => e.stopPropagation()}>
                          <label className="path-field">
                            <span className="path-label">{locale === 'zh' ? '短训最小提升 ΔAP（0=有提高即通过）' : 'Min ΔAP (0=any >0)'}</span>
                            <input
                              className="path-input"
                              type="number"
                              step="0.01"
                              min="0"
                              value={editGainMap[proj.projectId] ?? String(proj.minApGain ?? 0)}
                              onChange={(e) => setEditGainMap((prev) => ({ ...prev, [proj.projectId]: e.target.value }))}
                              disabled={!connected}
                            />
                          </label>
                          <label className="path-field">
                            <span className="path-label">{locale === 'zh' ? '短训步数（留空=默认）' : 'Short Steps (empty=default)'}</span>
                            <input
                              className="path-input"
                              type="number"
                              step="50"
                              min="0"
                              placeholder={locale === 'zh' ? '默认' : 'Default'}
                              value={editStepsMap[proj.projectId] ?? (proj.shortSteps ? String(proj.shortSteps) : '')}
                              onChange={(e) => setEditStepsMap((prev) => ({ ...prev, [proj.projectId]: e.target.value }))}
                              disabled={!connected}
                            />
                          </label>
                          {connected && onUpdateShortTrainConfig && (
                            <button
                              className="project-resume-btn"
                              type="button"
                              style={{ alignSelf: 'end', padding: '4px 10px' }}
                              onClick={() => {
                                const rawG = editGainMap[proj.projectId] ?? String(proj.minApGain ?? 0);
                                const rawS = editStepsMap[proj.projectId] ?? (proj.shortSteps ? String(proj.shortSteps) : '');
                                const gVal = rawG.trim() === '' ? 0 : Math.max(0, Number(rawG) || 0);
                                const sVal = rawS.trim() === '' ? null : (Number(rawS) > 0 ? Math.floor(Number(rawS)) : null);
                                onUpdateShortTrainConfig(proj.projectId, gVal, sVal);
                              }}
                            >
                              {locale === 'zh' ? '保存短训设置' : 'Save Short Config'}
                            </button>
                          )}
                        </div>

                        {/* Actions */}
                        <div className="project-detail-actions">
                          {proj.status === 'interrupted' && connected && (
                            <button className="project-resume-btn" onClick={(e) => { e.stopPropagation(); onResume(proj.projectId); }}>
                              {t('project.resume')}
                            </button>
                          )}
                          {(proj.status === 'running' || proj.status === 'queued') && connected && (
                            <button className="project-pause-btn" onClick={(e) => { e.stopPropagation(); onPause(proj.projectId); }}>
                              {t('project.pause')}
                            </button>
                          )}
                          {connected && (
                            <button className="project-restart-btn" onClick={(e) => {
                              e.stopPropagation();
                              if (window.confirm(t('project.restart_confirm', { id: proj.projectId }))) {
                                onRestart(proj.projectId);
                              }
                            }}>
                              {t('project.restart')}
                            </button>
                          )}
                          <button
                            className="project-delete-btn"
                            title={t('project.delete_title')}
                            onClick={(e) => {
                              e.stopPropagation();
                              if (window.confirm(t('project.delete_confirm', { id: proj.projectId }))) {
                                onDelete(proj.projectId);
                              }
                            }}
                          >
                            {t('project.delete')}
                          </button>
                        </div>
                      </div>
                    )}
                  </div>
                );
              })}
            </div>
          )}
        </div>
      )}
    </div>
  );
}

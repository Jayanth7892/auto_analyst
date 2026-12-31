// AutoAnalyst — Enterprise Data Intelligence Workspace
// Grounded InsightLens Multi-View Architecture (Extended IEEE TVCG 2025)
// View A1: Interactive Grounded Chat Assistant (Code Execution on df_clean)
// View A2: Deep Evidence & Inspection Panel
// View A3: Insight Gallery (Categorized Analytical Cards)
// View A4: Insight Minimap (Attribute × Insight Coverage Matrix)
// View A5: Topic Canvas (Analytical Perspectives & Hierarchy)
// + AutoAnalyst Extensions: Scikit-Learn Model Leaderboard, Profiling KPIs, Cleaning Audit

const { useState, useEffect, useRef } = React;

// ─── Professional Enterprise Glyph Set ───
const Icons = {
  Logo: () => (
    <svg className="w-5 h-5 text-white" viewBox="0 0 24 24" fill="none" stroke="currentColor" strokeWidth="2.2" strokeLinecap="round" strokeLinejoin="round">
      <rect width="18" height="18" x="3" y="3" rx="4" />
      <path d="M7 16V12M12 16V8M17 16v-5" />
    </svg>
  ),
  Upload: () => (
    <svg className="w-6 h-6 text-emerald-600" viewBox="0 0 24 24" fill="none" stroke="currentColor" strokeWidth="1.8" strokeLinecap="round" strokeLinejoin="round">
      <path d="M21 15v4a2 2 0 0 1-2 2H5a2 2 0 0 1-2-2v-4" />
      <polyline points="17 8 12 3 7 8" />
      <line x1="12" x2="12" y1="3" y2="15" />
    </svg>
  ),
  Chat: () => (
    <svg className="w-4 h-4 text-emerald-700" viewBox="0 0 24 24" fill="none" stroke="currentColor" strokeWidth="2" strokeLinecap="round" strokeLinejoin="round">
      <path d="M21 15a2 2 0 0 1-2 2H7l-4 4V5a2 2 0 0 1 2-2h14a2 2 0 0 1 2 2z" />
    </svg>
  ),
  Gallery: () => (
    <svg className="w-4 h-4 text-emerald-600" viewBox="0 0 24 24" fill="none" stroke="currentColor" strokeWidth="2" strokeLinecap="round" strokeLinejoin="round">
      <rect width="18" height="18" x="3" y="3" rx="3" />
      <path d="M3 9h18M9 21V9" />
    </svg>
  ),
  Minimap: () => (
    <svg className="w-4 h-4 text-emerald-600" viewBox="0 0 24 24" fill="none" stroke="currentColor" strokeWidth="2" strokeLinecap="round" strokeLinejoin="round">
      <rect width="7" height="7" x="3" y="3" rx="1.5" />
      <rect width="7" height="7" x="14" y="3" rx="1.5" />
      <rect width="7" height="7" x="14" y="14" rx="1.5" />
      <rect width="7" height="7" x="3" y="14" rx="1.5" />
    </svg>
  ),
  TopicTree: () => (
    <svg className="w-4 h-4 text-emerald-600" viewBox="0 0 24 24" fill="none" stroke="currentColor" strokeWidth="2" strokeLinecap="round" strokeLinejoin="round">
      <path d="M17 10h4v4h-4zM3 10h4v4H3zM10 3h4v4h-4zM10 17h4v4h-4z" />
      <path d="M12 7v10M7 12h10" />
    </svg>
  ),
  Brain: () => (
    <svg className="w-4 h-4 text-emerald-600" viewBox="0 0 24 24" fill="none" stroke="currentColor" strokeWidth="2" strokeLinecap="round" strokeLinejoin="round">
      <path d="M12 2a7 7 0 0 0-7 7c0 2.4 1.2 4.5 3 5.7V17a2 2 0 0 0 2 2h4a2 2 0 0 0 2-2v-2.3c1.8-1.2 3-3.3 3-5.7a7 7 0 0 0-7-7z" />
      <path d="M9 21h6" />
    </svg>
  ),
  FileText: () => (
    <svg className="w-4 h-4 text-emerald-600" viewBox="0 0 24 24" fill="none" stroke="currentColor" strokeWidth="2" strokeLinecap="round" strokeLinejoin="round">
      <path d="M14.5 2H6a2 2 0 0 0-2 2v16a2 2 0 0 0 2 2h12a2 2 0 0 0 2-2V7.5L14.5 2z" />
      <polyline points="14 2 14 8 20 8" />
    </svg>
  ),
  Check: () => (
    <svg className="w-3.5 h-3.5 text-emerald-600" viewBox="0 0 24 24" fill="none" stroke="currentColor" strokeWidth="2.5" strokeLinecap="round" strokeLinejoin="round">
      <polyline points="20 6 9 17 4 12" />
    </svg>
  ),
  Send: () => (
    <svg className="w-3.5 h-3.5" viewBox="0 0 24 24" fill="none" stroke="currentColor" strokeWidth="2.5" strokeLinecap="round" strokeLinejoin="round">
      <line x1="22" y1="2" x2="11" y2="13" />
      <polygon points="22 2 15 22 11 13 2 9 22 2" />
    </svg>
  ),
  Close: () => (
    <svg className="w-4 h-4" viewBox="0 0 24 24" fill="none" stroke="currentColor" strokeWidth="2" strokeLinecap="round" strokeLinejoin="round">
      <line x1="18" y1="6" x2="6" y2="18" />
      <line x1="6" y1="6" x2="18" y2="18" />
    </svg>
  ),
  ChevronRight: () => (
    <svg className="w-3.5 h-3.5" viewBox="0 0 24 24" fill="none" stroke="currentColor" strokeWidth="2" strokeLinecap="round" strokeLinejoin="round">
      <polyline points="9 18 15 12 9 6" />
    </svg>
  ),
  Copy: () => (
    <svg className="w-3.5 h-3.5" viewBox="0 0 24 24" fill="none" stroke="currentColor" strokeWidth="2" strokeLinecap="round" strokeLinejoin="round">
      <rect width="14" height="14" x="8" y="8" rx="2" ry="2" />
      <path d="M4 16c-1.1 0-2-.9-2-2V4c0-1.1.9-2 2-2h10c1.1 0 2 .9 2 2" />
    </svg>
  ),
  Refresh: () => (
    <svg className="w-3.5 h-3.5" viewBox="0 0 24 24" fill="none" stroke="currentColor" strokeWidth="2" strokeLinecap="round" strokeLinejoin="round">
      <path d="M3 12a9 9 0 0 1 9-9 9.75 9.75 0 0 1 6.74 2.74L21 8" />
      <path d="M21 3v5h-5" />
      <path d="M21 12a9 9 0 0 1-9 9 9.75 9.75 0 0 1-6.74-2.74L3 16" />
      <path d="M3 21v-5h5" />
    </svg>
  ),
  ChartBar: () => (
    <svg className="w-4 h-4 text-emerald-600" viewBox="0 0 24 24" fill="none" stroke="currentColor" strokeWidth="2" strokeLinecap="round" strokeLinejoin="round">
      <line x1="18" y1="20" x2="18" y2="10" />
      <line x1="12" y1="20" x2="12" y2="4" />
      <line x1="6" y1="20" x2="6" y2="14" />
    </svg>
  )
};

// ─── Reusable Interactive Chart.js Renderer (Clean Multi-Color Data Viz Palette) ───
const CHART_PALETTE = [
  '#3b82f6', '#10b981', '#f59e0b', '#8b5cf6',
  '#f43f5e', '#06b6d4', '#6366f1', '#84cc16'
];

function ChartCanvas({ spec, height = 220, compact = false }) {
  const canvasRef = useRef(null);
  const chartInstanceRef = useRef(null);

  useEffect(() => {
    if (!canvasRef.current || !spec || typeof window.Chart === 'undefined') return;

    if (chartInstanceRef.current) {
      chartInstanceRef.current.destroy();
      chartInstanceRef.current = null;
    }

    const ctx = canvasRef.current.getContext('2d');
    const rawType = (spec.chart_type || 'bar').toLowerCase();
    const isPieLike = rawType === 'pie' || rawType === 'doughnut';
    const isLine = rawType === 'line';
    const isScatter = rawType === 'scatter';
    const isHist = rawType === 'histogram';
    const chartJsType = isPieLike ? rawType : (isLine ? 'line' : (isScatter ? 'scatter' : 'bar'));

    let dataConfig;
    if (isScatter) {
      dataConfig = {
        datasets: [{
          label: `${spec.x_label || 'X'} vs ${spec.y_label || 'Y'}`,
          data: spec.points || [],
          backgroundColor: 'rgba(59, 130, 246, 0.68)',
          borderColor: '#2563eb',
          pointRadius: compact ? 2.5 : 3.5,
          pointHoverRadius: 5,
        }]
      };
    } else if (spec.datasets && Array.isArray(spec.datasets)) {
      dataConfig = {
        labels: spec.labels || [],
        datasets: spec.datasets.map((ds, i) => ({
          label: ds.label,
          data: ds.data,
          backgroundColor: CHART_PALETTE[i % CHART_PALETTE.length] + 'cc',
          borderColor: CHART_PALETTE[i % CHART_PALETTE.length],
          borderWidth: 1.5,
          borderRadius: 4,
        }))
      };
    } else {
      const vals = spec.values || [];
      const bgColors = isPieLike
        ? vals.map((_, i) => CHART_PALETTE[i % CHART_PALETTE.length] + 'e6')
        : isLine
        ? 'rgba(59, 130, 246, 0.12)'
        : isHist
        ? 'rgba(59, 130, 246, 0.78)'
        : vals.map((v, i) => (v < 0 ? 'rgba(244, 63, 94, 0.8)' : CHART_PALETTE[i % CHART_PALETTE.length] + 'd9'));

      const borderColors = isPieLike
        ? '#ffffff'
        : isLine
        ? '#2563eb'
        : isHist
        ? '#2563eb'
        : vals.map((v, i) => (v < 0 ? '#e11d48' : CHART_PALETTE[i % CHART_PALETTE.length]));

      dataConfig = {
        labels: spec.labels || [],
        datasets: [{
          label: spec.y_label || spec.title || 'Value',
          data: vals,
          backgroundColor: bgColors,
          borderColor: borderColors,
          borderWidth: isPieLike ? 2 : (isLine ? 2.5 : 1),
          borderRadius: (isPieLike || isLine) ? 0 : (isHist ? 2 : 5),
          barPercentage: isHist ? 0.96 : 0.72,
          categoryPercentage: isHist ? 0.96 : 0.8,
          fill: isLine,
          tension: isLine ? 0.32 : 0,
          pointRadius: isLine ? (compact ? 2 : 3.5) : 0,
          pointBackgroundColor: '#2563eb',
        }]
      };
    }

    const optionsConfig = {
      responsive: true,
      maintainAspectRatio: false,
      animation: { duration: 300 },
      plugins: {
        legend: {
          display: isPieLike || (spec.datasets && spec.datasets.length > 1),
          position: isPieLike ? (compact ? 'right' : 'bottom') : 'top',
          labels: {
            color: '#334155',
            boxWidth: 10,
            padding: compact ? 8 : 12,
            font: { family: '"JetBrains Mono", monospace', size: compact ? 10 : 11 }
          }
        },
        tooltip: {
          backgroundColor: '#ffffff',
          titleColor: '#0f172a',
          bodyColor: '#334155',
          borderColor: '#cbd5e1',
          borderWidth: 1,
          padding: 9
        }
      },
      scales: isPieLike ? {} : {
        x: {
          grid: { color: 'rgba(15, 23, 42, 0.06)', drawBorder: false },
          ticks: {
            color: '#475569',
            maxRotation: 35,
            autoSkip: true,
            maxTicksLimit: compact ? 6 : 12,
            font: { family: '"JetBrains Mono", monospace', size: compact ? 9 : 10 }
          },
          title: (!compact && spec.x_label) ? {
            display: true,
            text: spec.x_label,
            color: '#64748b',
            font: { family: '"JetBrains Mono", monospace', size: 10 }
          } : { display: false }
        },
        y: {
          grid: { color: 'rgba(15, 23, 42, 0.06)', drawBorder: false },
          ticks: {
            color: '#475569',
            maxTicksLimit: compact ? 4 : 6,
            font: { family: '"JetBrains Mono", monospace', size: compact ? 9 : 10 }
          },
          title: (!compact && spec.y_label) ? {
            display: true,
            text: spec.y_label,
            color: '#64748b',
            font: { family: '"JetBrains Mono", monospace', size: 10 }
          } : { display: false }
        }
      }
    };

    chartInstanceRef.current = new window.Chart(ctx, {
      type: chartJsType,
      data: dataConfig,
      options: optionsConfig
    });

    return () => {
      if (chartInstanceRef.current) {
        chartInstanceRef.current.destroy();
        chartInstanceRef.current = null;
      }
    };
  }, [spec, compact]);

  if (!spec || typeof window.Chart === 'undefined') return null;

  return (
    <div style={{ height: `${height}px` }} className="w-full relative">
      <canvas ref={canvasRef}></canvas>
    </div>
  );
}

// ─── Main Application Component ───
function App() {
  const [step, setStep] = useState('upload'); // 'upload' | 'configure' | 'running' | 'workspace'
  const [fileData, setFileData] = useState(null);
  const [mode, setMode] = useState('exploratory'); // 'exploratory' | 'predictive'
  const [targetCol, setTargetCol] = useState('__none__');
  const [jobId, setJobId] = useState(null);
  const [progressMsg, setProgressMsg] = useState('Initializing pipeline...');
  const [result, setResult] = useState(null);

  // Active view inside the right pane
  const [activeRightView, setActiveRightView] = useState('insights'); // 'insights' | 'ml' | 'data' | 'cleaning'

  // Selected insight for View A2 (Insight Details Modal / Drawer)
  const [selectedInsight, setSelectedInsight] = useState(null);

  // Filters for Coordinated Views
  const [selectedTopic, setSelectedTopic] = useState(null);
  const [selectedAttr, setSelectedAttr] = useState(null);

  // Chat conversation (View A1: Left Pane)
  const [chatMessages, setChatMessages] = useState([
    {
      sender: 'assistant',
      text: "Hi! Ask me anything about your data in your own words. I work out the numbers from your file, and I'll save useful findings to the Insights tab."
    }
  ]);
  const [chatInput, setChatInput] = useState('');
  const [chatLoading, setChatLoading] = useState(false);
  const [copiedIdx, setCopiedIdx] = useState(null);
  const chatContainerRef = useRef(null);

  useEffect(() => {
    if (chatContainerRef.current) {
      chatContainerRef.current.scrollTop = chatContainerRef.current.scrollHeight;
    }
  }, [chatMessages, chatLoading]);

  // Upload file
  const handleUpload = async (file) => {
    if (!file) return;
    const formData = new FormData();
    formData.append('file', file);
    try {
      const resp = await fetch('/api/preview', { method: 'POST', body: formData });
      const data = await resp.json();
      if (data.error) {
        alert(data.error);
        return;
      }
      setFileData(data);
      setTargetCol('__auto__');
      setMode('exploratory');
      setStep('configure');
    } catch (err) {
      alert('Upload failed: ' + err.message);
    }
  };

  // Sample file
  const handleSample = async (name) => {
    try {
      const resp = await fetch(`/api/preview/sample/${name}`, { method: 'POST' });
      const data = await resp.json();
      if (data.error) {
        alert(data.error);
        return;
      }
      setFileData(data);
      setTargetCol('__auto__');
      setMode(name === 'housing' ? 'predictive' : 'exploratory');
      setStep('configure');
    } catch (err) {
      alert('Could not load sample: ' + err.message);
    }
  };

  // Launch pipeline
  const handleRun = async () => {
    setStep('running');
    setProgressMsg('Strategy & Cleaning Agents analyzing dataset schema...');

    const letAiDecide = mode === 'predictive' && targetCol === '__auto__';
    let detectedProblemType = 'classification';
    if (mode === 'exploratory') {
      detectedProblemType = 'exploratory';
    } else if (fileData?.column_profiles && fileData.column_profiles[targetCol]) {
      const prof = fileData.column_profiles[targetCol];
      if (prof.inferred_type === 'numeric' && (prof.unique_count > 15 || (prof.dtype && String(prof.dtype).includes('float')))) {
        detectedProblemType = 'regression';
      }
    }

    const payload = {
      file_id: fileData.file_id,
      target_col: mode === 'exploratory' ? '__none__' : targetCol,
      problem_type: letAiDecide ? null : detectedProblemType,
      models: (mode === 'exploratory' || letAiDecide) ? [] : (
        detectedProblemType === 'regression'
          ? ['Random Forest', 'Gradient Boosting', 'Decision Tree', 'Linear Regression']
          : ['Random Forest', 'Gradient Boosting', 'Decision Tree', 'Logistic Regression']
      ),
      test_size: 0.2
    };

    try {
      const resp = await fetch('/api/run', {
        method: 'POST',
        headers: { 'Content-Type': 'application/json' },
        body: JSON.stringify(payload)
      });
      const data = await resp.json();
      if (data.error) {
        alert(data.error);
        setStep('configure');
        return;
      }
      setJobId(data.job_id);
      pollJob(data.job_id);
    } catch (err) {
      alert('Execution failed: ' + err.message);
      setStep('configure');
    }
  };

  // Poll job status
  const pollJob = (id) => {
    const timer = setInterval(async () => {
      try {
        const resp = await fetch(`/api/job/${id}`);
        const data = await resp.json();

        if (data.progress && data.progress.length > 0) {
          const last = data.progress[data.progress.length - 1];
          setProgressMsg(last.narration || last.message || 'Executing grounded pipeline...');
        }

        if (data.status === 'completed') {
          clearInterval(timer);
          setResult(data.result);
          setStep('workspace');
        } else if (data.status === 'failed') {
          clearInterval(timer);
          alert('Analysis error: ' + (data.error || 'Failed'));
          setStep('configure');
        }
      } catch (err) {
        console.error(err);
      }
    }, 600);
  };

  // Chat Q&A Interaction (InsightLens View A1)
  const handleSendChat = async (queryText) => {
    const q = queryText || chatInput;
    if (!q || !q.trim() || !jobId) return;

    setChatMessages(prev => [...prev, { sender: 'user', text: q }]);
    setChatInput('');
    setChatLoading(true);

    try {
      const resp = await fetch('/api/chat', {
        method: 'POST',
        headers: { 'Content-Type': 'application/json' },
        body: JSON.stringify({ job_id: jobId, question: q })
      });
      const data = await resp.json();

      setChatMessages(prev => [
        ...prev,
        {
          sender: 'assistant',
          text: data.answer || data.error || 'No answer returned.',
          chart: data.chart || null,
          hasInsight: !!data.new_insight,
          newInsight: data.new_insight
        }
      ]);

      // Dynamic InsightLens Organization: update gallery, topic tree, minimap, visualizations & modeling
      if (data.new_insight || data.visualizations || data.modeling) {
        setResult(prev => ({
          ...prev,
          insights: data.new_insight ? [...(prev?.insights || []), data.new_insight] : (prev?.insights || []),
          organization: data.organization || prev?.organization,
          visualizations: data.visualizations || prev?.visualizations,
          modeling: data.modeling || prev?.modeling,
          strategy: data.strategy || prev?.strategy
        }));
      }
    } catch (err) {
      setChatMessages(prev => [...prev, { sender: 'assistant', text: 'Error contacting assistant: ' + err.message }]);
    } finally {
      setChatLoading(false);
    }
  };

  const copyFinding = (text, idx) => {
    navigator.clipboard.writeText(text);
    setCopiedIdx(idx);
    setTimeout(() => setCopiedIdx(null), 2000);
  };

  return (
    <div className={`${step === 'workspace' ? 'h-screen overflow-hidden' : 'min-h-screen'} bg-[#f7faf8] text-slate-900 flex flex-col font-sans antialiased selection:bg-emerald-600 selection:text-white`}>
      {/* ─── Top Header: Enterprise App Bar ─── */}
      <header className="border-b border-slate-200 bg-white px-6 py-3 flex items-center justify-between shrink-0 z-30">
        <div className="flex items-center gap-3">
          <div className="w-8 h-8 rounded-lg bg-emerald-600 text-white flex items-center justify-center font-bold shadow-sm">
            <Icons.Logo />
          </div>
          <div className="flex items-center gap-2">
            <span className="font-bold text-sm tracking-tight text-slate-900">AutoAnalyst</span>
            {fileData && (
              <>
                <span className="text-slate-300">/</span>
                <span className="text-[13px] text-slate-600 truncate max-w-[200px]">
                  {fileData.filename}
                </span>
              </>
            )}
          </div>
        </div>

        {/* Pipeline Stage Indicators */}
        {fileData && step === 'workspace' && (
          <div className="hidden lg:flex items-center gap-2 text-xs">
            <span className="px-2.5 py-0.5 rounded bg-emerald-50 text-emerald-700 border border-emerald-200 flex items-center gap-1.5">
              <span className="w-1.5 h-1.5 rounded-full bg-emerald-500"></span> File read
            </span>
            <span className="px-2.5 py-0.5 rounded bg-emerald-50 text-emerald-700 border border-emerald-200 flex items-center gap-1.5">
              <span className="w-1.5 h-1.5 rounded-full bg-emerald-500"></span> Cleaned
            </span>
            <span className="px-2.5 py-0.5 rounded bg-emerald-50 text-emerald-700 border border-emerald-200 flex items-center gap-1.5">
              <span className="w-1.5 h-1.5 rounded-full bg-emerald-500"></span> Analysed
            </span>
            <span className="px-2.5 py-0.5 rounded bg-emerald-50 text-emerald-700 border border-emerald-200 flex items-center gap-1.5">
              <span className="w-1.5 h-1.5 rounded-full bg-emerald-500"></span> Insights
            </span>
            {result?.modeling && !result.modeling.skipped && (
              <span className="px-2.5 py-0.5 rounded bg-teal-50 text-teal-700 border border-teal-200 flex items-center gap-1.5">
                <span className="w-1.5 h-1.5 rounded-full bg-teal-500"></span> Models tested
              </span>
            )}
          </div>
        )}

        <div className="flex items-center gap-3">
          {fileData && step !== 'upload' && (
            <>
              <span className="text-[13px] text-slate-600 hidden sm:inline px-2.5 py-1 rounded bg-slate-50 border border-slate-200">
                {(fileData.n_rows || 0).toLocaleString()} rows × {fileData.n_cols || 0} columns
              </span>
              <button
                onClick={() => { setStep('upload'); setFileData(null); setResult(null); setJobId(null); }}
                className="text-[13px] text-slate-700 hover:text-emerald-700 px-3 py-1.5 rounded-lg bg-white hover:bg-emerald-50 border border-slate-300 hover:border-emerald-300 transition-all flex items-center gap-1.5 font-medium"
              >
                <Icons.Refresh /> <span>New file</span>
              </button>
            </>
          )}
        </div>
      </header>

      {/* ─── Main Content Canvas ─── */}
      <main className={`flex-1 flex flex-col ${step === 'workspace' ? 'min-h-0 overflow-hidden' : 'overflow-y-auto'}`}>
        {step === 'upload' && (
          <div className="max-w-4xl w-full mx-auto px-4 py-12 flex-1 flex flex-col justify-center">
            <HumanUploadView onUpload={handleUpload} onSample={handleSample} />
          </div>
        )}

        {step === 'configure' && (
          <div className="max-w-xl w-full mx-auto px-4 py-12 flex-1 flex flex-col justify-center">
            <HumanConfigureView
              fileData={fileData}
              mode={mode}
              setMode={setMode}
              targetCol={targetCol}
              setTargetCol={setTargetCol}
              onBack={() => setStep('upload')}
              onRun={handleRun}
            />
          </div>
        )}

        {step === 'running' && (
          <div className="max-w-md w-full mx-auto px-4 py-16 flex-1 flex flex-col justify-center">
            <HumanRunningView message={progressMsg} />
          </div>
        )}

        {/* ─── WORKSPACE: FULL INSIGHTLENS MULTI-VIEW LAYOUT ─── */}
        {step === 'workspace' && result && (
          <InsightLensMultiViewWorkspace
            jobId={jobId}
            result={result}
            setResult={setResult}
            fileData={fileData}
            activeRightView={activeRightView}
            setActiveRightView={setActiveRightView}
            selectedInsight={selectedInsight}
            setSelectedInsight={setSelectedInsight}
            selectedTopic={selectedTopic}
            setSelectedTopic={setSelectedTopic}
            selectedAttr={selectedAttr}
            setSelectedAttr={setSelectedAttr}
            chatMessages={chatMessages}
            chatInput={chatInput}
            setChatInput={setChatInput}
            chatLoading={chatLoading}
            onSendChat={handleSendChat}
            copiedIdx={copiedIdx}
            onCopy={copyFinding}
            chatContainerRef={chatContainerRef}
          />
        )}
      </main>

      <footer className="border-t border-slate-200 py-2 px-6 text-center text-xs text-slate-500 bg-white flex items-center justify-between shrink-0">
        <div className="flex items-center gap-2">
          <span className="w-1.5 h-1.5 rounded-full bg-emerald-500"></span>
          <span>Python calculates the numbers. AI explains them.</span>
        </div>
        <div className="text-slate-500 hidden sm:inline">
          Extends InsightLens (IEEE TVCG 2025)
        </div>
      </footer>
    </div>
  );
}

// ─── 1. UPLOAD VIEW ───
function HumanUploadView({ onUpload, onSample }) {
  const [dragActive, setDragActive] = useState(false);

  return (
    <div className="space-y-8 my-auto">
      <div className="text-center space-y-3">
        <div className="inline-flex items-center gap-2 px-3 py-1 rounded-md text-[13px] font-semibold bg-emerald-50 text-emerald-700 border border-emerald-200">
          <span>Numbers calculated by Python, explained by AI</span>
        </div>
        <h1 className="text-3xl sm:text-4xl font-extrabold tracking-tight text-slate-900">
          Understand your data in plain words
        </h1>
        <p className="text-sm text-slate-600 max-w-xl mx-auto leading-relaxed">
          Upload a spreadsheet to get the main findings, charts and predictions, then ask questions about it.
        </p>
      </div>

      <div
        onDragOver={(e) => { e.preventDefault(); setDragActive(true); }}
        onDragLeave={() => setDragActive(false)}
        onDrop={(e) => { e.preventDefault(); setDragActive(false); onUpload(e.dataTransfer.files[0]); }}
        onClick={() => document.getElementById('file-upload-input').click()}
        className={`p-10 rounded-2xl border-2 border-dashed transition-all duration-200 cursor-pointer text-center space-y-3 max-w-xl mx-auto shadow-sm ${
          dragActive
            ? 'border-emerald-500 bg-emerald-50 shadow-md'
            : 'border-slate-300 hover:border-emerald-500 bg-white hover:bg-emerald-50/40'
        }`}
      >
        <input
          id="file-upload-input"
          type="file"
          accept=".csv,.xlsx,.xls"
          className="hidden"
          onChange={(e) => onUpload(e.target.files[0])}
        />
        <div className="w-12 h-12 rounded-xl bg-emerald-50 text-emerald-600 border border-emerald-200 flex items-center justify-center mx-auto">
          <Icons.Upload />
        </div>
        <div className="space-y-1">
          <div className="text-sm font-semibold text-slate-900">
            Click to choose a file, or drag it here
          </div>
          <div className="text-[13px] text-slate-500">
            Accepts CSV and Excel files (<span className="text-emerald-700 font-semibold">.csv, .xlsx</span>)
          </div>
        </div>
      </div>

      {/* Built-in Benchmark Datasets */}
      <div className="space-y-3 max-w-xl mx-auto">
        <div className="text-xs uppercase tracking-wider text-slate-500 text-center flex items-center justify-center gap-3">
          <span className="w-10 h-px bg-slate-300"></span>
          <span>Or try an example</span>
          <span className="w-10 h-px bg-slate-300"></span>
        </div>
        <div className="grid grid-cols-1 sm:grid-cols-2 gap-3">
          <button
            onClick={() => onSample('breast_cancer')}
            className="p-3.5 rounded-xl border border-slate-200 bg-white hover:bg-emerald-50/60 hover:border-emerald-300 text-left transition-all flex items-center justify-between shadow-sm"
          >
            <div>
              <div className="text-[13px] font-semibold text-slate-900">Breast cancer tests</div>
              <div className="text-xs text-slate-500 mt-0.5">569 patients</div>
            </div>
            <div className="text-emerald-600">
              <Icons.ChevronRight />
            </div>
          </button>

          <button
            onClick={() => onSample('housing')}
            className="p-3.5 rounded-xl border border-slate-200 bg-white hover:bg-emerald-50/60 hover:border-emerald-300 text-left transition-all flex items-center justify-between shadow-sm"
          >
            <div>
              <div className="text-[13px] font-semibold text-slate-900">House prices</div>
              <div className="text-xs text-slate-500 mt-0.5">500 houses</div>
            </div>
            <div className="text-emerald-600">
              <Icons.ChevronRight />
            </div>
          </button>
        </div>
      </div>
    </div>
  );
}

// ─── 2. CONFIGURE VIEW ───
function HumanConfigureView({ fileData, mode, setMode, targetCol, setTargetCol, onBack, onRun }) {
  return (
    <div className="max-w-xl mx-auto w-full my-auto space-y-5 py-6">
      <div>
        <button
          onClick={onBack}
          className="text-[13px] text-emerald-700 hover:text-emerald-800 mb-2 inline-flex items-center gap-1.5 font-semibold transition-colors"
        >
          ← Choose another file
        </button>
        <h2 className="text-2xl font-bold text-slate-900 tracking-tight">
          What do you want to do?
        </h2>
        <p className="text-[13px] text-slate-600 mt-1">
          Your file: <span className="font-semibold text-emerald-700">{fileData?.filename || 'dataset'}</span>
        </p>
      </div>

      <div className="space-y-3">
        {/* Exploratory */}
        <div
          onClick={() => setMode('exploratory')}
          className={`p-4 rounded-xl border transition-all cursor-pointer flex items-start gap-3.5 shadow-sm ${
            mode === 'exploratory'
              ? 'border-emerald-500 bg-emerald-50/50 ring-1 ring-emerald-500/30'
              : 'border-slate-200 bg-white hover:border-emerald-300 hover:bg-emerald-50/20'
          }`}
        >
          <input
            type="radio"
            checked={mode === 'exploratory'}
            onChange={() => setMode('exploratory')}
            className="mt-1 accent-emerald-600 w-4 h-4 cursor-pointer"
          />
          <div className="flex-1">
            <div className="text-sm font-semibold text-slate-900 flex items-center justify-between">
              <span>Explore my data</span>
              <span className="text-[11px] px-2 py-0.5 rounded bg-slate-100 text-slate-600 border border-slate-200">InsightLens</span>
            </div>
            <p className="text-[13px] text-slate-600 mt-1 leading-relaxed">
              Find the main patterns, differences and problems, sorted into topics.
            </p>
          </div>
        </div>

        {/* Predictive ML */}
        <div
          onClick={() => setMode('predictive')}
          className={`p-4 rounded-xl border transition-all cursor-pointer flex items-start gap-3.5 shadow-sm ${
            mode === 'predictive'
              ? 'border-emerald-500 bg-emerald-50/50 ring-1 ring-emerald-500/30'
              : 'border-slate-200 bg-white hover:border-emerald-300 hover:bg-emerald-50/20'
          }`}
        >
          <input
            type="radio"
            checked={mode === 'predictive'}
            onChange={() => setMode('predictive')}
            className="mt-1 accent-emerald-600 w-4 h-4 cursor-pointer"
          />
          <div className="flex-1">
            <div className="text-sm font-semibold text-slate-900 flex items-center justify-between">
              <span>Explore and predict</span>
              <span className="text-[11px] px-2 py-0.5 rounded bg-emerald-100 text-emerald-800 border border-emerald-200 font-semibold">AutoAnalyst</span>
            </div>
            <p className="text-[13px] text-slate-600 mt-1 leading-relaxed">
              Also test several machine learning models and see which one predicts best.
            </p>

            {mode === 'predictive' && (
              <div className="mt-3.5 pt-3 border-t border-slate-200 space-y-2">
                <div className="flex items-center justify-between">
                  <label className="text-xs text-slate-600 uppercase tracking-wider font-semibold">
                    What should it predict?
                  </label>
                  {targetCol && fileData?.column_profiles?.[targetCol] && (
                    <span className={`text-[11px] px-2 py-0.5 rounded font-semibold ${
                      (fileData.column_profiles[targetCol].inferred_type === 'numeric' && (fileData.column_profiles[targetCol].unique_count > 15 || String(fileData.column_profiles[targetCol].dtype).includes('float')))
                        ? 'bg-teal-50 text-teal-700 border border-teal-200'
                        : 'bg-emerald-50 text-emerald-700 border border-emerald-200'
                    }`}>
                      {(fileData.column_profiles[targetCol].inferred_type === 'numeric' && (fileData.column_profiles[targetCol].unique_count > 15 || String(fileData.column_profiles[targetCol].dtype).includes('float')))
                        ? 'Predicts a number'
                        : 'Predicts a category'}
                    </span>
                  )}
                </div>
                <select
                  value={targetCol}
                  onChange={(e) => setTargetCol(e.target.value)}
                  className="w-full bg-white border border-slate-300 rounded-lg px-3 py-2 text-[13px] text-slate-900 focus:outline-none focus:border-emerald-600"
                >
                  <option value="__auto__">✨ Let AI decide (Strategy Agent)</option>
                  {(fileData?.columns || []).map(c => (
                    <option key={c} value={c}>{c}</option>
                  ))}
                </select>
                {targetCol === '__auto__' && (
                  <p className="text-xs text-slate-500 leading-relaxed">
                    The Strategy Agent will choose what to predict and which models to try, and tell you why.
                  </p>
                )}
              </div>
            )}
          </div>
        </div>
      </div>

      <button
        onClick={onRun}
        className="w-full py-3 rounded-xl bg-emerald-600 hover:bg-emerald-700 text-white font-semibold text-[13px] transition-colors flex items-center justify-center gap-2 shadow-sm"
      >
        <span>Analyse my data</span>
        <Icons.ChevronRight />
      </button>
    </div>
  );
}

// ─── 3. RUNNING VIEW ───
function HumanRunningView({ message }) {
  return (
    <div className="max-w-md mx-auto w-full my-auto text-center space-y-4 py-10 px-8 rounded-2xl bg-white border border-slate-200 shadow-md">
      <div className="relative w-12 h-12 mx-auto flex items-center justify-center">
        <div className="w-12 h-12 rounded-full border-2 border-emerald-100 border-t-emerald-600 animate-spin"></div>
      </div>
      <div className="space-y-2">
        <h3 className="text-sm font-semibold text-slate-900">
          Analysing your data
        </h3>
        <p className="text-[13px] text-slate-600 bg-emerald-50/60 border border-emerald-200 rounded-lg px-3 py-1.5 inline-block max-w-sm">
          {message}
        </p>
      </div>
    </div>
  );
}

// ─── HELPER: STRUCTURED CHAT RENDERING ───
function parseInlineMarkdown(str) {
  if (!str) return '';
  const parts = str.split(/(\*\*[^*]+\*\*)/g);
  return parts.map((part, i) => {
    if (part.startsWith('**') && part.endsWith('**')) {
      return (
        <strong key={i} className="font-semibold text-slate-900">
          {part.slice(2, -2)}
        </strong>
      );
    }
    return part;
  });
}

function renderGroundedAnswer(text) {
  if (!text) return null;
  const lines = text.split('\n');
  return (
    <div className="space-y-2 text-[13px] leading-relaxed">
      {lines.map((line, idx) => {
        let trimmed = line.trim();
        if (!trimmed) return null;

        trimmed = trimmed.replace(/^_\s*\*\*/, '**').replace(/^_\s*-/, '-').replace(/^_\s*/, '');

        const isHeader = (trimmed.startsWith('**') && trimmed.endsWith('**') && trimmed.length < 50) ||
                         (trimmed.endsWith(':') && trimmed.length < 40 && !trimmed.startsWith('-'));

        if (isHeader) {
          return (
            <p key={idx} className="pt-1 font-semibold text-slate-900">
              {trimmed.replace(/\*\*/g, '')}
            </p>
          );
        }

        if (trimmed.startsWith('- ') || trimmed.startsWith('* ')) {
          const bulletText = trimmed.substring(2);
          return (
            <div key={idx} className="flex items-start gap-2 pl-1 py-0.5 text-slate-700">
              <span className="text-emerald-600 font-bold mt-0.5 text-[13px] leading-none">•</span>
              <span className="flex-1">{parseInlineMarkdown(bulletText)}</span>
            </div>
          );
        }

        return (
          <p key={idx} className="text-slate-800">
            {parseInlineMarkdown(trimmed)}
          </p>
        );
      })}
    </div>
  );
}

// ─── HELPER: the counts behind a finding ───
// Finds the computed statistic whose figures the finding quotes. Returns null when none clearly matches,
// so the page never shows a calculation that belongs to another finding.
function findCalculation(item, eda) {
  const text = `${item.headline || ''} ${item.narrative || ''}`.replace(/(\d),(?=\d)/g, '$1');
  const shown = (text.match(/\d+(?:\.\d+)?/g) || []).map(n => [Number(n), (n.split('.')[1] || '').length]);
  const quotes = v => shown.some(([n, d]) => Math.abs(n - v) <= 0.5 * Math.pow(10, -d) + 1e-9 && (d > 0 || Number.isInteger(v)));

  const rate = (eda.outcome_rates || []).find(r => {
    const pcts = r.groups.map(g => g.pct);
    return quotes(Math.max(...pcts)) && quotes(Math.min(...pcts));
  });
  if (rate) return {
    title: `Share of rows with ${rate.outcome_column} = ${rate.outcome_value}, by ${rate.group_column}`,
    rows: rate.groups.slice(0, 8).map(g => [`${rate.group_column}: ${g.value}`, `${g.count} of ${g.size} rows`, `${g.pct}%`])
  };

  const avg = (eda.group_by_insights || []).find(g => quotes(g.best_mean) && quotes(g.worst_mean));
  if (avg) return {
    title: `Average ${avg.numeric_column}, by ${avg.categorical_column}`,
    rows: [[avg.best_category, 'highest average', avg.best_mean.toLocaleString()], [avg.worst_category, 'lowest average', avg.worst_mean.toLocaleString()],
           ['All rows', 'average', avg.overall_mean.toLocaleString()]]
  };

  const empty = Object.entries(eda.missing_summary || {}).filter(([, m]) => quotes(m.pct) && quotes(m.count));
  if (empty.length) return {
    title: 'Empty values in your file',
    rows: empty.map(([col, m]) => [col, `${m.count.toLocaleString()} rows empty`, `${m.pct}%`])
  };

  for (const [col, c] of Object.entries(eda.cohort_competition || {})) {
    const hits = c.top_leaders.filter(l => quotes(l.share_pct));
    if (hits.length >= 2) return {
      title: `Share of rows, by ${col}`,
      rows: hits.map(l => [l.name, `${l.count.toLocaleString()} rows`, `${l.share_pct}%`])
    };
  }
  return null;
}

// ─── 4. THE COMPLETE INSIGHTLENS MULTI-VIEW WORKSPACE ───
function InsightLensMultiViewWorkspace({
  jobId,
  result,
  setResult,
  fileData,
  activeRightView,
  setActiveRightView,
  selectedInsight,
  setSelectedInsight,
  selectedTopic,
  setSelectedTopic,
  selectedAttr,
  setSelectedAttr,
  chatMessages,
  chatInput,
  setChatInput,
  chatLoading,
  onSendChat,
  copiedIdx,
  onCopy,
  chatContainerRef
}) {
  const insights = result.insights || [];
  const eda = result.eda || {};
  const cleaning = result.cleaning || {};
  const modeling = result.modeling || {};
  const organization = result.organization || {};
  const topicTree = organization.topic_tree || [];
  const minimap = organization.attribute_minimap || {};
  const coverage = organization.coverage_stats || {};
  const visualizations = result.visualizations || eda.visualizations || [];

  const [chartCategoryFilter, setChartCategoryFilter] = useState('all');
  const [chartTypeOverrides, setChartTypeOverrides] = useState({});
  const [quickTargetCol, setQuickTargetCol] = useState('__auto__');
  const [quickTraining, setQuickTraining] = useState(false);

  // The gallery stays hidden until the user picks a topic, a column or "All Perspectives"
  const [showAllInsights, setShowAllInsights] = useState(false);
  const canPick = topicTree.length > 0 || Object.keys(minimap).length > 0;
  const galleryOpen = showAllInsights || selectedTopic || selectedAttr || !canPick;
  const allActive = showAllInsights && !selectedTopic;

  const handleQuickTrain = async () => {
    if (!jobId || quickTraining) return;
    setQuickTraining(true);
    try {
      const resp = await fetch(`/api/job/${jobId}/train`, {
        method: 'POST',
        headers: { 'Content-Type': 'application/json' },
        body: JSON.stringify({ target_col: quickTargetCol })
      });
      const data = await resp.json();
      if (data.error) {
        alert('Modeling error: ' + data.error);
      } else if (data.modeling) {
        setResult(prev => ({
          ...prev,
          modeling: data.modeling,
          strategy: data.strategy || prev?.strategy
        }));
      }
    } catch (err) {
      alert('Failed to train models: ' + err.message);
    } finally {
      setQuickTraining(false);
    }
  };

  const findChartForInsight = (item) => {
    if (!item || !visualizations.length) return null;
    if (item.chart_id) {
      const exact = visualizations.find(v => v.id === item.chart_id);
      if (exact) return exact;
    }
    const attrs = (item.attributes_involved || []).map(a => String(a).toLowerCase());
    if (attrs.length > 0) {
      const matched = visualizations.find(v =>
        (v.attributes || []).some(va => attrs.includes(String(va).toLowerCase()))
      );
      if (matched) return matched;
    }
    return null;
  };

  // Build ML Leaderboard comparison chart if modeling results exist
  const mlChartSpec = (!modeling.skipped && modeling.results && Object.keys(modeling.results).length > 0) ? (() => {
    const entries = Object.entries(modeling.results);
    const isClf = entries[0][1].accuracy !== undefined;
    return {
      id: 'ml_leaderboard_chart',
      title: isClf ? 'Model Accuracy vs. F1 Score (%)' : 'Model R² Score Comparison',
      chart_type: 'bar',
      x_label: 'Algorithm',
      y_label: isClf ? 'Score (%)' : 'R² Score',
      labels: entries.map(([name]) => name),
      datasets: isClf ? [
        { label: 'Accuracy (%)', data: entries.map(([, m]) => Number((m.accuracy * 100).toFixed(2))) },
        { label: 'F1 Score (%)', data: entries.map(([, m]) => Number(((m.f1_score || 0) * 100).toFixed(2))) }
      ] : [
        { label: 'R² Score', data: entries.map(([, m]) => Number((m.r2_score !== undefined ? m.r2_score : (m.r2 || 0)).toFixed(4))) }
      ]
    };
  })() : null;

  // Filter insights based on active Topic Tree or Attribute Minimap selection
  const filteredInsights = insights.filter((item, idx) => {
    if (selectedTopic) {
      const itemTopic = (item.topic || '').toLowerCase();
      const targetTopic = selectedTopic.toLowerCase();
      const node = topicTree.find(n => n.name === selectedTopic);
      if (node) {
        if (!node.insight_indices.includes(idx)) return false;
      } else if (!itemTopic.includes(targetTopic) && !targetTopic.includes(itemTopic)) {
        return false;
      }
    }
    if (selectedAttr) {
      const attrs = item.attributes_involved || [];
      if (!attrs.includes(selectedAttr)) {
        const text = `${item.headline || ''} ${item.narrative || ''}`.toLowerCase();
        if (!text.includes(selectedAttr.toLowerCase())) return false;
      }
    }
    return true;
  });

  return (
    <div className="flex-1 flex flex-col lg:flex-row h-full min-h-0 overflow-hidden bg-[#f7faf8]">
      {/* ═══════════════════════════════════════════════════════════════════ */}
      {/* LEFT PANE: Grounded Chat Window (InsightLens View A1)             */}
      {/* ═══════════════════════════════════════════════════════════════════ */}
      <div className="w-full lg:w-[420px] xl:w-[460px] border-r border-slate-200 bg-white flex flex-col h-full min-h-0 flex-shrink-0 overflow-hidden">
        {/* Chat Header */}
        <div className="p-3.5 border-b border-slate-200 bg-white flex items-center justify-between shrink-0">
          <div className="flex items-center gap-2.5">
            <span className="p-1.5 rounded-lg bg-emerald-50 text-emerald-700 border border-emerald-200">
              <Icons.Chat />
            </span>
            <div>
              <div className="text-[13px] font-semibold text-slate-900">Ask about your data</div>
              <div className="text-[11px] text-slate-500">Answers are calculated from your file</div>
            </div>
          </div>
        </div>

        {/* Quick Query Suggestions */}
        <div className="p-2.5 border-b border-slate-200 bg-[#f8fbf9] flex flex-wrap items-center gap-1.5 text-[13px] shrink-0">
          {[
            ["Main findings", "What are the main things I should know?"],
            ["Best model", "Which model is best for this dataset?"],
            ["Show a pie chart", "Show me a pie chart"],
            ["Anything unusual?", "Is anything unusual in this data?"]
          ].map(([label, q], i) => (
            <button
              key={i}
              onClick={() => onSendChat(q)}
              className="px-2.5 py-1 rounded bg-white hover:bg-emerald-50 text-slate-700 hover:text-emerald-800 border border-slate-200 hover:border-emerald-300 text-xs whitespace-nowrap transition-colors shadow-sm"
            >
              {label}
            </button>
          ))}
        </div>

        {/* Chat Messages Stream */}
        <div ref={chatContainerRef} className="flex-1 min-h-0 p-4 overflow-y-auto space-y-3.5 bg-[#f9fbfa]">
          {chatMessages.map((msg, i) => (
            <div
              key={i}
              className={`flex ${msg.sender === 'user' ? 'justify-end' : 'justify-start'}`}
            >
              <div
                className={`max-w-[94%] rounded-xl px-4 py-3 text-[13px] leading-relaxed ${
                  msg.sender === 'user'
                    ? 'bg-emerald-600 text-white font-medium shadow-sm'
                    : 'bg-white text-slate-800 border border-slate-200 shadow-sm'
                }`}
              >
                {msg.sender === 'user' ? (
                  <div className="whitespace-pre-wrap">{msg.text}</div>
                ) : (
                  renderGroundedAnswer(msg.text)
                )}

                {/* Inline Grounded Visualization when requested in chat */}
                {msg.sender === 'assistant' && msg.chart && (
                  <div className="mt-3 p-3 rounded-lg bg-[#f8fbf9] border border-emerald-200 space-y-2">
                    <div className="flex items-center justify-between gap-2">
                      <span className="text-xs font-semibold text-slate-900 truncate">{msg.chart.title}</span>
                      <span className="text-[9px] uppercase px-1.5 py-0.5 rounded bg-emerald-100 text-emerald-800 border border-emerald-200">
                        {msg.chart.chart_type}
                      </span>
                    </div>
                    <ChartCanvas spec={msg.chart} height={175} compact={true} />
                  </div>
                )}

                {/* InsightLens Integration: Extracted Insight Card */}
                {msg.hasInsight && msg.newInsight && (
                  <button
                    onClick={() => {
                      setSelectedInsight(msg.newInsight);
                      setActiveRightView('insights');
                    }}
                    className="mt-3 text-xs text-emerald-700 hover:text-emerald-900 font-medium flex items-center gap-1"
                  >
                    <Icons.Check /> Saved to Insights · View
                  </button>
                )}
              </div>
            </div>
          ))}
          {chatLoading && (
            <div className="flex justify-start">
              <div className="bg-white rounded-xl px-3 py-2 text-[13px] text-slate-600 flex items-center gap-2 border border-slate-200 shadow-sm">
                <span className="w-1.5 h-1.5 rounded-full bg-emerald-500 animate-ping"></span>
                <span className="text-xs">Checking your data...</span>
              </div>
            </div>
          )}
        </div>

        {/* Chat Input */}
        <form
          onSubmit={(e) => { e.preventDefault(); onSendChat(); }}
          className="p-3 border-t border-slate-200 bg-white flex items-center gap-2 shrink-0"
        >
          <input
            type="text"
            value={chatInput}
            onChange={(e) => setChatInput(e.target.value)}
            placeholder="Ask anything about your data..."
            className="flex-1 bg-white border border-slate-300 rounded-lg px-3 py-2 text-[13px] text-slate-900 placeholder-slate-400 focus:outline-none focus:border-emerald-600"
          />
          <button
            type="submit"
            disabled={chatLoading || !chatInput.trim()}
            className="px-3 py-2 rounded-lg bg-emerald-600 hover:bg-emerald-700 text-white text-[13px] font-semibold disabled:opacity-40 transition-colors flex items-center gap-1 shrink-0"
          >
            <Icons.Send />
          </button>
        </form>
      </div>

      {/* ═══════════════════════════════════════════════════════════════════ */}
      {/* RIGHT PANE: InsightLens Exploration & Management Views            */}
      {/* ═══════════════════════════════════════════════════════════════════ */}
      <div className="flex-1 flex flex-col h-full min-h-0 overflow-hidden bg-[#f7faf8]">
        {/* Modern Segmented Navigation Tabs */}
        <div className="border-b border-slate-200 bg-white px-5 py-2.5 flex items-center justify-between shrink-0 gap-3">
          <div className="segmented-nav">
            <button
              onClick={() => setActiveRightView('insights')}
              className={`segmented-btn ${activeRightView === 'insights' ? 'active' : ''}`}
            >
              <Icons.Gallery />
              <span>Insights</span>
              <span className="text-[11px] px-1.5 py-0.2 rounded bg-emerald-50 text-emerald-700 border border-emerald-200">
                {insights.length}
              </span>
            </button>

            <button
              onClick={() => setActiveRightView('charts')}
              className={`segmented-btn ${activeRightView === 'charts' ? 'active' : ''}`}
            >
              <Icons.ChartBar />
              <span>Charts</span>
              <span className="text-[11px] px-1.5 py-0.2 rounded bg-emerald-50 text-emerald-700 border border-emerald-200">
                {visualizations.length}
              </span>
            </button>

            <button
              onClick={() => setActiveRightView('ml')}
              className={`segmented-btn ${activeRightView === 'ml' ? 'active' : ''}`}
            >
              <Icons.Brain />
              <span>Predictions</span>
            </button>

            <button
              onClick={() => setActiveRightView('data')}
              className={`segmented-btn ${activeRightView === 'data' ? 'active' : ''}`}
            >
              <Icons.Minimap />
              <span>Data</span>
            </button>

            <button
              onClick={() => setActiveRightView('cleaning')}
              className={`segmented-btn ${activeRightView === 'cleaning' ? 'active' : ''}`}
            >
              <Icons.FileText />
              <span>Cleaning</span>
            </button>
          </div>

        </div>

        {/* View Body */}
        <div className="flex-1 min-h-0 overflow-y-auto p-5 space-y-4">
          {/* Executive Synthesis Card */}
          {activeRightView === 'insights' && result.executive_summary && (
            <div className="briefing-card p-5 rounded-xl">
              <div className="flex items-center justify-between mb-2">
                <span className="text-[11px] uppercase tracking-wider text-emerald-700 font-bold">
                  Summary
                </span>
                <span className="text-[11px] text-slate-500">
                  Written by the Insight Agent
                </span>
              </div>
              <p className="text-[13px] text-slate-700 leading-relaxed font-sans">
                {result.executive_summary}
              </p>
            </div>
          )}

          {/* ─── TAB A: INSIGHTLENS CORE VIEWS (A3 + A4 + A5) ─── */}
          {activeRightView === 'insights' && (
            <div className="space-y-4">
              {/* VIEW A5: Topic Canvas (Hierarchical Topic Tree) */}
              {topicTree && topicTree.length > 0 && (
                <div className="p-4 rounded-xl saas-card space-y-2.5">
                  <div className="flex items-center justify-between text-xs">
                    <div className="flex items-center gap-2">
                      <Icons.TopicTree />
                      <span className="font-semibold text-slate-800 uppercase tracking-wider">
                        Topics
                      </span>
                    </div>
                    {!galleryOpen && <span className="text-slate-500">Click a topic or a column to see its findings</span>}
                    {selectedTopic && (
                      <button
                        onClick={() => setSelectedTopic(null)}
                        className="text-emerald-700 hover:text-emerald-900 text-xs underline font-medium"
                      >
                        Clear
                      </button>
                    )}
                  </div>
                  <div className="flex items-center gap-1.5 flex-wrap">
                    <button
                      onClick={() => { setShowAllInsights(!allActive); setSelectedTopic(null); }}
                      className={`px-3 py-1 rounded-md text-[13px] font-medium transition-colors border ${
                        allActive
                          ? 'bg-emerald-600 text-white border-emerald-600 shadow-sm'
                          : 'bg-white text-slate-600 hover:text-emerald-800 border-slate-200 hover:border-emerald-300'
                      }`}
                    >
                      All topics ({insights.length})
                    </button>
                    {topicTree.map(node => (
                      <button
                        key={node.name}
                        onClick={() => { setShowAllInsights(false); setSelectedTopic(selectedTopic === node.name ? null : node.name); }}
                        className={`px-3 py-1 rounded-md text-[13px] font-medium transition-colors border flex items-center gap-1.5 ${
                          selectedTopic === node.name
                            ? 'bg-emerald-600 text-white border-emerald-600 shadow-sm'
                            : 'bg-white text-slate-600 hover:text-emerald-800 border-slate-200 hover:border-emerald-300'
                        }`}
                      >
                        <span>{node.name}</span>
                        <span className="text-[11px] opacity-80">({node.total_count})</span>
                      </button>
                    ))}
                  </div>
                </div>
              )}

              {/* VIEW A4: Insight Minimap (Attribute Coverage Matrix) */}
              {minimap && Object.keys(minimap).length > 0 && (
                <div className="p-4 rounded-xl saas-card space-y-3">
                  <div className="flex items-center justify-between text-xs">
                    <div className="flex items-center gap-2">
                      <Icons.Minimap />
                      <span className="font-semibold text-slate-800 uppercase tracking-wider">
                        Columns explored (Minimap)
                      </span>
                      <span className="text-slate-500 text-[11px]">
                        {coverage.explored_attributes || 0} of {coverage.total_attributes || 0} ({coverage.coverage_pct || 0}%)
                      </span>
                    </div>
                    {selectedAttr && (
                      <button
                        onClick={() => setSelectedAttr(null)}
                        className="text-emerald-700 hover:text-emerald-900 text-xs underline font-medium"
                      >
                        Clear
                      </button>
                    )}
                  </div>

                  {/* Attribute Matrix Chips */}
                  <div className="flex items-center gap-1.5 flex-wrap">
                    {Object.entries(minimap).map(([col, info]) => {
                      const isSelected = selectedAttr === col;
                      const isExplored = info.status === 'explored';
                      return (
                        <button
                          key={col}
                          onClick={() => {
                            if (!isExplored) {
                              setChatInput(`What are the main patterns in '${col}'?`);
                            } else {
                              setSelectedAttr(isSelected ? null : col);
                            }
                          }}
                          className={`px-2.5 py-1 rounded text-xs transition-all border flex items-center gap-1.5 ${
                            isSelected
                              ? 'bg-emerald-600 border-emerald-700 text-white shadow-sm'
                              : isExplored
                              ? 'bg-emerald-50 border-emerald-200 text-emerald-900 hover:border-emerald-400'
                              : 'bg-slate-50 border-dashed border-slate-300 text-slate-500 hover:border-emerald-400 hover:text-emerald-700'
                          }`}
                          title={isExplored ? `${info.count} findings use ${col}. Click to see them.` : `No findings about ${col} yet. Click to ask about it.`}
                        >
                          <span className={`w-1.5 h-1.5 rounded-full ${isSelected ? 'bg-white' : (isExplored ? 'bg-emerald-500' : 'bg-slate-400')}`}></span>
                          <span className="truncate max-w-[140px]">{col}</span>
                          <span className="opacity-75 text-[11px]">({info.count})</span>
                        </button>
                      );
                    })}
                  </div>
                </div>
              )}

              {/* Active Filter Indicator */}
              {(selectedTopic || selectedAttr) && (
                <div className="px-4 py-2 rounded-lg bg-emerald-50 border border-emerald-200 text-[13px] text-emerald-900 flex items-center justify-between">
                  <div className="flex items-center gap-2">
                    <span className="text-emerald-700">Showing:</span>
                    {selectedTopic && <span className="font-semibold text-emerald-950">Topic: {selectedTopic}</span>}
                    {selectedAttr && <span className="text-emerald-700 font-semibold">Column: {selectedAttr}</span>}
                    <span className="text-emerald-700 text-xs">({filteredInsights.length})</span>
                  </div>
                  <button
                    onClick={() => { setSelectedTopic(null); setSelectedAttr(null); }}
                    className="text-[13px] text-emerald-700 hover:text-emerald-950 underline font-medium"
                  >
                    Clear
                  </button>
                </div>
              )}

              {/* VIEW A3: Insight Gallery (opens after a topic or column is picked) */}
              {galleryOpen && (
              <div className="space-y-3">
                <div className="flex items-center justify-between text-[13px] text-slate-600">
                  <span className="font-semibold uppercase tracking-wider text-slate-800">
                    {filteredInsights.length} {filteredInsights.length === 1 ? 'finding' : 'findings'}
                  </span>
                  <span className="text-xs text-slate-500">Click a card to see how it was calculated</span>
                </div>

                <div className="grid grid-cols-1 md:grid-cols-2 gap-3.5">
                  {filteredInsights.length > 0 ? (
                    filteredInsights.map((item, idx) => (
                      <InsightGalleryCard
                        key={idx}
                        item={item}
                        index={idx}
                        onSelect={() => setSelectedInsight(item)}
                        onCopy={onCopy}
                        isCopied={copiedIdx === idx}
                      />
                    ))
                  ) : (
                    <div className="col-span-2 p-8 text-center text-[13px] text-slate-500 saas-card space-y-2">
                      <div>No findings match both choices.</div>
                      <button
                        onClick={() => { setSelectedTopic(null); setSelectedAttr(null); }}
                        className="px-3 py-1.5 rounded bg-emerald-600 hover:bg-emerald-700 text-white text-[13px] font-medium"
                      >
                        Clear
                      </button>
                    </div>
                  )}
                </div>
              </div>
              )}
            </div>
          )}

          {/* ─── TAB A2: DATASET VISUALIZATIONS GALLERY ─── */}
          {activeRightView === 'charts' && (
            <div className="space-y-4">
              <div className="p-4 rounded-xl saas-card flex flex-wrap items-center justify-between gap-3">
                <div>
                  <div className="text-[13px] font-semibold text-slate-900">
                    Charts from your data
                  </div>
                  <div className="text-xs text-slate-500">
                    {visualizations.length} charts, drawn from numbers calculated by Python
                  </div>
                </div>
                <div className="flex items-center gap-1.5 flex-wrap">
                  {[
                    { id: 'all', label: 'All' },
                    { id: 'temporal', label: 'Over time' },
                    { id: 'comparison', label: 'Comparisons' },
                    { id: 'composition', label: 'Shares' },
                    { id: 'distribution', label: 'Spread' },
                    { id: 'correlation', label: 'Links' },
                  ].map(tab => (
                    <button
                      key={tab.id}
                      onClick={() => setChartCategoryFilter(tab.id)}
                      className={`px-2.5 py-1 rounded-md text-xs font-medium border transition-colors ${
                        chartCategoryFilter === tab.id
                          ? 'bg-emerald-600 text-white border-emerald-600 shadow-sm'
                          : 'bg-white text-slate-600 hover:text-emerald-800 border-slate-200 hover:border-emerald-300'
                      }`}
                    >
                      {tab.label}
                    </button>
                  ))}
                </div>
              </div>

              {visualizations.filter(v => chartCategoryFilter === 'all' || v.category === chartCategoryFilter).length > 0 ? (
                <div className="grid grid-cols-1 xl:grid-cols-2 gap-4">
                  {visualizations
                    .filter(v => chartCategoryFilter === 'all' || v.category === chartCategoryFilter)
                    .map(chart => {
                      const activeType = chartTypeOverrides[chart.id] || chart.chart_type;
                      const effectiveSpec = { ...chart, chart_type: activeType };
                      const canSwitch = Array.isArray(chart.labels) && Array.isArray(chart.values) && chart.chart_type !== 'histogram';

                      return (
                        <div key={chart.id} className="p-4 rounded-xl saas-card space-y-3 flex flex-col justify-between">
                          <div className="flex items-start justify-between gap-3">
                            <div className="space-y-0.5 min-w-0">
                              <div className="text-[13px] font-bold text-slate-900 truncate">{chart.title}</div>
                              {chart.subtitle && (
                                <div className="text-xs text-slate-500 truncate">{chart.subtitle}</div>
                              )}
                            </div>

                            {canSwitch ? (
                              <div className="flex items-center gap-1 bg-slate-100 p-0.5 rounded-md border border-slate-200 shrink-0">
                                {['bar', 'pie', 'line'].map(t => (
                                  <button
                                    key={t}
                                    onClick={() => setChartTypeOverrides(prev => ({ ...prev, [chart.id]: t }))}
                                    className={`px-2 py-0.5 rounded text-[11px] uppercase transition-colors ${
                                      activeType === t
                                        ? 'bg-emerald-600 text-white shadow-sm'
                                        : 'text-slate-600 hover:text-emerald-800'
                                    }`}
                                  >
                                    {t}
                                  </button>
                                ))}
                              </div>
                            ) : (
                              <span className="text-[11px] uppercase px-2 py-0.5 rounded bg-emerald-50 text-emerald-700 border border-emerald-200 shrink-0">
                                {activeType}
                              </span>
                            )}
                          </div>

                          <div className="p-3 rounded-lg bg-[#fbfdfc] border border-slate-200">
                            <ChartCanvas spec={effectiveSpec} height={240} />
                          </div>

                          {chart.attributes && chart.attributes.length > 0 && (
                            <div className="flex items-center gap-1.5 flex-wrap text-[11px]">
                              <span className="text-slate-500">Columns:</span>
                              {chart.attributes.map(a => (
                                <span key={a} className="px-1.5 py-0.5 rounded bg-emerald-50 border border-emerald-200 text-emerald-800">
                                  {a}
                                </span>
                              ))}
                            </div>
                          )}
                        </div>
                      );
                    })}
                </div>
              ) : (
                <div className="p-8 text-center text-[13px] text-slate-500 saas-card">
                  No charts of this type. Choose "All" to see every chart.
                </div>
              )}
            </div>
          )}

          {/* ─── TAB B: ML LEADERBOARD & EXPLANATION ─── */}
          {activeRightView === 'ml' && (
            <div className="space-y-4">
              {!modeling.skipped && modeling.results && Object.keys(modeling.results).length > 0 ? (
                <>
                  {/* What is being predicted, and who chose it */}
                  <div className="p-4 rounded-xl saas-card text-[13px] text-slate-700 leading-relaxed space-y-1">
                    <div>
                      Predicting <strong className="text-slate-900">{modeling.target_col}</strong>
                      <span className="text-slate-500">
                        {' '}· {{ agent: 'chosen by the Strategy Agent', fallback: 'chosen by a backup rule' }[result?.strategy?.decided_by] || 'chosen by you'}
                        {modeling.train_size ? ` · trained on ${modeling.train_size} rows, tested on ${modeling.test_size}` : ''}
                      </span>
                    </div>
                    {['agent', 'fallback'].includes(result?.strategy?.decided_by) && result.strategy.reasoning && (
                      <p className="text-slate-600">{result.strategy.reasoning}</p>
                    )}
                  </div>

                  <div className="p-4 rounded-xl saas-card space-y-3">
                    <div className="flex items-center justify-between">
                      <div className="text-[13px] font-semibold text-slate-900">
                        How well each model predicts
                      </div>
                      <span className="px-2.5 py-0.5 rounded text-[13px] bg-emerald-100 text-emerald-800 border border-emerald-200 font-semibold">
                        Best: {modeling.best_model}
                      </span>
                    </div>

                    <div className="divide-y divide-slate-200 text-[13px] border border-slate-200 rounded-lg overflow-hidden">
                      {Object.entries(modeling.results).map(([name, m]) => {
                        const isWinner = name === modeling.best_model;
                        const isClassification = m.accuracy !== undefined;
                        const r2Val = m.r2_score !== undefined ? m.r2_score : (m.r2 !== undefined ? m.r2 : m.score);

                        return (
                          <div key={name} className={`p-3 flex items-center justify-between table-row-hover ${isWinner ? 'bg-emerald-50/70 border-l-4 border-emerald-600' : 'bg-white'}`}>
                            <div className="flex items-center gap-2">
                              <span className={`font-medium ${isWinner ? 'text-emerald-900 font-semibold' : 'text-slate-800'}`}>
                                {name}
                              </span>
                              {isWinner && (
                                <span className="text-[11px] uppercase font-bold tracking-wider px-1.5 py-0.5 rounded bg-emerald-600 text-white">
                                  Best
                                </span>
                              )}
                            </div>
                            <div className="text-right space-x-3 text-slate-600">
                              {isClassification ? (
                                <>
                                  <span>Accuracy: <strong className="text-slate-900">{(m.accuracy * 100).toFixed(1)}%</strong></span>
                                  {m.f1_score !== undefined && (
                                    <span>• F1: <strong className="text-slate-900">{(m.f1_score * 100).toFixed(1)}%</strong></span>
                                  )}
                                  {m.precision !== undefined && (
                                    <span className="hidden sm:inline">• Precision: <strong className="text-slate-800">{(m.precision * 100).toFixed(1)}%</strong></span>
                                  )}
                                </>
                              ) : (
                                <>
                                  <span>R² Score: <strong className={r2Val < 0 ? 'text-rose-600' : 'text-slate-900'}>{typeof r2Val === 'number' ? r2Val.toFixed(4) : (r2Val ?? 'N/A')}</strong></span>
                                  {m.mae !== undefined && (
                                    <span>• MAE: <strong className="text-slate-800">{typeof m.mae === 'number' ? m.mae.toLocaleString() : m.mae}</strong></span>
                                  )}
                                  {m.rmse !== undefined && (
                                    <span>• RMSE: <strong className="text-slate-800">{typeof m.rmse === 'number' ? m.rmse.toLocaleString() : m.rmse}</strong></span>
                                  )}
                                </>
                              )}
                            </div>
                          </div>
                        );
                      })}
                    </div>
                  </div>

                  {/* Honest warning when the best model is weak or the test set is tiny */}
                  {modeling.warning && (
                    <div className="p-3 rounded-xl bg-amber-50 border border-amber-200 text-[13px] text-amber-900 leading-relaxed">
                      <strong>Use with care: </strong>{modeling.warning}
                    </div>
                  )}

                  {/* Model Comparison Chart */}
                  {mlChartSpec && (
                    <div className="p-4 rounded-xl saas-card space-y-3">
                      <div className="text-[13px] font-semibold text-slate-900">
                        Models side by side
                      </div>
                      <div className="p-3 rounded-lg bg-[#fbfdfc] border border-slate-200">
                        <ChartCanvas spec={mlChartSpec} height={220} />
                      </div>
                    </div>
                  )}

                  {/* Model Explanation Agent Output */}
                  {modeling.explanation && (
                    <div className="p-4 rounded-xl saas-card space-y-2">
                      <div className="text-[13px] font-semibold text-emerald-700 flex items-center gap-1.5">
                        <Icons.Brain />
                        <span>In simple words</span>
                      </div>
                      <p className="text-[13px] text-slate-700 leading-relaxed font-sans">
                        {modeling.explanation}
                      </p>
                    </div>
                  )}

                  {/* Feature Importance Bar */}
                  {modeling.feature_importance && modeling.feature_importance.length > 0 && (
                    <div className="p-4 rounded-xl saas-card space-y-3">
                      <div className="text-[13px] font-semibold text-slate-900">
                        What the best model relies on most
                      </div>
                      <div className="space-y-2">
                        {modeling.feature_importance.slice(0, 6).map(([feat, imp]) => {
                          const pct = Math.round(imp * 100);
                          return (
                            <div key={feat} className="space-y-1">
                              <div className="flex justify-between text-[13px]">
                                <span className="text-slate-800">{feat}</span>
                                <span className="text-emerald-700 font-semibold">{(imp * 100).toFixed(1)}%</span>
                              </div>
                              <div className="w-full h-1.5 bg-slate-100 rounded-full overflow-hidden">
                                <div className="bg-emerald-600 h-full rounded-full" style={{ width: `${Math.min(pct, 100)}%` }}></div>
                              </div>
                            </div>
                          );
                        })}
                      </div>
                    </div>
                  )}

                  {/* Recovery Agent Self-Healing Notes */}
                  {modeling.skipped_models && modeling.skipped_models.length > 0 && (
                    <div className="p-4 rounded-xl bg-amber-50 border border-amber-200 space-y-2">
                      <div className="text-[13px] font-semibold text-amber-800 flex items-center gap-1.5">
                        <span className="w-2 h-2 rounded-full bg-amber-500"></span>
                        <span>Problems fixed by the Recovery Agent</span>
                      </div>
                      <div className="space-y-1.5 text-[13px] text-slate-700">
                        {modeling.skipped_models.map((sm, smIdx) => (
                          <div key={smIdx} className="p-2.5 rounded bg-white border border-amber-200 flex flex-col gap-1">
                            <div className="flex items-center justify-between text-slate-800">
                              <span className="font-semibold text-amber-900">{sm.model}</span>
                              <span className="text-[11px] text-amber-700">{sm.recovery_action || 'Safe Handled'}</span>
                            </div>
                            <div className="text-xs text-slate-600">{sm.recovery_reason}</div>
                          </div>
                        ))}
                      </div>
                    </div>
                  )}
                </>
              ) : (
                <div className="p-8 text-center text-[13px] text-slate-500 saas-card space-y-4">
                  <div className="space-y-1.5">
                    <div className="text-sm text-slate-900 font-semibold">No predictions yet</div>
                    <p className="max-w-md mx-auto text-slate-600">
                      Choose a column to predict, or let AI choose one. Several models will be tested for you.
                    </p>
                  </div>
                  <div className="flex flex-col sm:flex-row items-center justify-center gap-2.5 max-w-md mx-auto">
                    <select
                      value={quickTargetCol}
                      onChange={e => setQuickTargetCol(e.target.value)}
                      className="w-full sm:w-auto flex-1 bg-white border border-slate-300 rounded-lg px-3 py-2 text-[13px] text-slate-800 focus:outline-none focus:border-emerald-600"
                    >
                      <option value="__auto__">Let AI decide (Strategy Agent)</option>
                      {(fileData?.columns || Object.keys(minimap)).map(col => (
                        <option key={col} value={col}>{col}</option>
                      ))}
                    </select>
                    <button
                      onClick={handleQuickTrain}
                      disabled={quickTraining}
                      className="w-full sm:w-auto px-4 py-2 rounded-lg bg-emerald-600 hover:bg-emerald-700 disabled:opacity-60 text-white font-semibold text-[13px] transition-colors shadow-sm"
                    >
                      {quickTraining ? 'Testing models...' : 'Test models'}
                    </button>
                  </div>
                </div>
              )}
            </div>
          )}

          {/* ─── TAB C: DATA METRICS & PROFILING ─── */}
          {activeRightView === 'data' && (
            <div className="space-y-4">
              <div className="grid grid-cols-2 sm:grid-cols-4 gap-3">
                <div className="metric-kpi-card">
                  <div className="text-xs text-slate-500 uppercase">Rows</div>
                  <div className="text-xl font-bold text-slate-900 mt-1">
                    {(eda.n_rows || fileData.n_rows || 0).toLocaleString()}
                  </div>
                </div>

                <div className="metric-kpi-card">
                  <div className="text-xs text-slate-500 uppercase">Columns</div>
                  <div className="text-xl font-bold text-slate-900 mt-1">
                    {eda.n_cols || fileData.n_cols || 0}
                  </div>
                </div>

                <div className="metric-kpi-card">
                  <div className="text-xs text-slate-500 uppercase">Repeated rows removed</div>
                  <div className="text-xl font-bold text-slate-900 mt-1">
                    {cleaning.duplicates_removed || 0}
                  </div>
                </div>

                <div className="metric-kpi-card">
                  <div className="text-xs text-slate-500 uppercase">Columns explored</div>
                  <div className="text-xl font-bold text-emerald-600 mt-1">
                    {coverage.coverage_pct || 0}%
                  </div>
                </div>
              </div>

              {/* Categorical Distribution Progress Bars */}
              {eda.categorical_distributions && Object.keys(eda.categorical_distributions).length > 0 && (
                <div className="p-4 rounded-xl saas-card space-y-3">
                  <div className="text-[13px] font-semibold text-slate-900">
                    Most common values
                  </div>
                  <div className="grid grid-cols-1 md:grid-cols-2 gap-4">
                    {Object.entries(eda.categorical_distributions).filter(([, d]) => Math.max(...Object.values(d)) >= 2).slice(0, 4).map(([col, dist]) => (
                      <div key={col} className="p-3 rounded-lg bg-[#f9fbfa] border border-slate-200 space-y-2">
                        <div className="text-[13px] font-semibold text-slate-800 truncate">{col}</div>
                        <div className="space-y-1.5">
                          {Object.entries(dist).slice(0, 4).map(([cat, pct]) => (
                            <div key={cat} className="space-y-0.5">
                              <div className="flex justify-between text-[13px]">
                                <span className="text-slate-600 truncate">{cat}</span>
                                <span className="text-emerald-700 font-semibold">{pct}%</span>
                              </div>
                              <div className="w-full h-1.5 bg-slate-200 rounded-full overflow-hidden">
                                <div className="bg-emerald-600 h-full rounded-full" style={{ width: `${Math.min(pct, 100)}%` }}></div>
                              </div>
                            </div>
                          ))}
                        </div>
                      </div>
                    ))}
                  </div>
                </div>
              )}
            </div>
          )}

          {/* ─── TAB D: CLEANING AUDIT & RECOVERY AGENT ─── */}
          {activeRightView === 'cleaning' && (
            <div className="space-y-4">
              <div className="p-4 rounded-xl saas-card space-y-3">
                <div className="flex items-center justify-between">
                  <div className="text-[13px] font-semibold text-slate-900">
                    What was cleaned
                  </div>
                  <span className="text-xs text-slate-500">
                    {Object.keys(cleaning.actions_taken || {}).length} columns changed
                  </span>
                </div>
                <div className="divide-y divide-slate-200 text-[13px] border border-slate-200 rounded-lg overflow-hidden">
                  {cleaning.actions_taken && Object.keys(cleaning.actions_taken).length > 0 ? (
                    Object.entries(cleaning.actions_taken).map(([col, act], idx) => (
                      <div key={idx} className="p-3 bg-white flex items-start justify-between gap-4">
                        <span className="text-slate-900 font-semibold">{col}</span>
                        <span className="text-slate-600 text-right">{act}</span>
                      </div>
                    ))
                  ) : (
                    <div className="p-4 text-center text-slate-500 text-[13px] bg-white">
                      Nothing needed cleaning.
                    </div>
                  )}
                </div>
              </div>

              {/* Recovery Agent Self-Healing Audit */}
              <div className="p-4 rounded-xl saas-card space-y-3">
                <div className="flex items-center justify-between">
                  <div className="text-[13px] font-semibold text-emerald-800 flex items-center gap-1.5">
                    <span className="w-2 h-2 rounded-full bg-emerald-500"></span>
                    <span>Problems fixed by the Recovery Agent</span>
                  </div>
                </div>

                {cleaning.recoveries && cleaning.recoveries.length > 0 ? (
                  <div className="space-y-2">
                    {cleaning.recoveries.map((rec, rIdx) => (
                      <div key={rIdx} className="p-3 rounded-lg bg-amber-50 border border-amber-200 space-y-1.5 text-[13px]">
                        <div className="flex items-center justify-between">
                          <span className="text-amber-900 font-semibold">{rec.column}</span>
                          <span className="px-1.5 py-0.5 rounded text-[11px] bg-amber-100 text-amber-800 border border-amber-300">
                            Action: {rec.recovery_action}
                          </span>
                        </div>
                        <div className="text-slate-700 text-xs">
                          <strong>Problem:</strong> {rec.error}
                        </div>
                        <div className="text-amber-800 text-xs">
                          <strong>What was done:</strong> {rec.recovery_reason}
                        </div>
                      </div>
                    ))}
                  </div>
                ) : (
                  <div className="p-3 rounded-lg bg-emerald-50 border border-emerald-200 text-[13px] text-emerald-800 flex items-center gap-2">
                    <span className="text-emerald-600 font-bold">✓</span>
                    <span>Cleaning ran without errors, so nothing needed fixing.</span>
                  </div>
                )}
              </div>
            </div>
          )}
        </div>
      </div>

      {/* ═══════════════════════════════════════════════════════════════════ */}
      {/* MODAL / DRAWER: Insight Details Panel (InsightLens View A2)       */}
      {/* ═══════════════════════════════════════════════════════════════════ */}
      {selectedInsight && (
        <div className="fixed inset-0 z-50 modal-overlay flex items-center justify-center p-4">
          <div className="max-w-2xl w-full modal-window rounded-2xl p-6 space-y-4 max-h-[90vh] overflow-y-auto">
            <div className="flex items-center justify-between border-b border-slate-200 pb-3">
              <span className="text-xs uppercase tracking-wider px-2 py-0.5 rounded bg-emerald-50 text-emerald-700 border border-emerald-200 font-semibold">
                {selectedInsight.topic || 'Finding'}
              </span>
              <button
                onClick={() => setSelectedInsight(null)}
                className="text-slate-500 hover:text-slate-900 p-1 rounded-lg hover:bg-slate-100 transition-colors"
              >
                <Icons.Close />
              </button>
            </div>

            <h3 className="text-base font-bold text-slate-900 leading-snug">
              {selectedInsight.headline}
            </h3>

            <div className="space-y-1.5">
              <div className="text-xs uppercase text-slate-500 font-semibold">What we found</div>
              <p className="text-[13px] text-slate-700 leading-relaxed font-sans bg-[#f8fbf9] p-3.5 rounded-lg border border-slate-200">
                {selectedInsight.narrative}
              </p>
            </div>

            {/* Shows that Python, not the AI, produced the numbers */}
            {(() => {
              const calc = findCalculation(selectedInsight, eda);
              return (
                <div className="space-y-1.5">
                  <div className="text-xs uppercase text-emerald-700 font-semibold">How was this calculated?</div>
                  <div className="text-[13px] text-slate-700 bg-white border border-emerald-200 rounded-lg p-3.5 space-y-2 leading-relaxed">
                    {calc && (
                      <>
                        <div className="font-semibold text-slate-900">{calc.title}</div>
                        <table className="w-full">
                          <tbody>
                            {calc.rows.map(([name, working, value]) => (
                              <tr key={name} className="border-b border-slate-100 last:border-0">
                                <td className="py-1.5 pr-3">{name}</td>
                                <td className="py-1.5 pr-3 text-slate-600">{working}</td>
                                <td className="py-1.5 text-right font-semibold text-slate-900 tabular-nums">{value}</td>
                              </tr>
                            ))}
                          </tbody>
                        </table>
                      </>
                    )}
                    <p className="text-slate-600">
                      Python calculated the numbers from your {(eda.n_rows || 0).toLocaleString()} rows. AI wrote the sentence, and each number in it was checked against Python's results.
                    </p>
                  </div>
                </div>
              );
            })()}

            {/* InsightLens View A2: Supporting Visualization Evidence (Vis) */}
            {(() => {
              const linkedChart = findChartForInsight(selectedInsight);
              if (!linkedChart) return null;
              return (
                <div className="space-y-1.5">
                  <div className="flex items-center justify-between text-xs uppercase text-emerald-700 font-semibold">
                    <span>Chart</span>
                    <span className="text-slate-500 normal-case">{linkedChart.title}</span>
                  </div>
                  <div className="p-3 rounded-lg bg-[#fbfdfc] border border-slate-200">
                    <ChartCanvas spec={linkedChart} height={220} />
                  </div>
                </div>
              );
            })()}

            {selectedInsight.attributes_involved && selectedInsight.attributes_involved.length > 0 && (
              <div className="space-y-1.5">
                <div className="text-xs uppercase text-slate-500 font-semibold">Columns used</div>
                <div className="flex items-center gap-1.5 flex-wrap">
                  {selectedInsight.attributes_involved.map(attr => (
                    <span key={attr} className="px-2 py-0.5 rounded bg-emerald-50 text-emerald-800 border border-emerald-200 text-[13px]">
                      {attr}
                    </span>
                  ))}
                </div>
              </div>
            )}

            {selectedInsight.takeaway && (
              <div className="space-y-1.5 pt-1">
                <div className="text-xs uppercase text-emerald-700 font-semibold">What you can do</div>
                <div className="text-[13px] text-emerald-900 bg-emerald-50 border border-emerald-200 p-3.5 rounded-lg leading-relaxed">
                  {selectedInsight.takeaway}
                </div>
              </div>
            )}

            <div className="pt-2 flex justify-end">
              <button
                onClick={() => setSelectedInsight(null)}
                className="px-4 py-1.5 rounded-lg bg-emerald-600 hover:bg-emerald-700 text-white text-[13px] font-medium transition-colors"
              >
                Close
              </button>
            </div>
          </div>
        </div>
      )}
    </div>
  );
}

// ─── Sub-Component: Insight Gallery Card (InsightLens View A3) ───
function InsightGalleryCard({ item, index, onSelect, onCopy, isCopied }) {
  let topic = item.topic || "Finding";
  let headline = item.headline || `Finding #${index + 1}`;
  let narrative = item.narrative || "";
  let takeaway = item.takeaway || "";
  let attributes = item.attributes_involved || [];

  const copyString = `${headline}\n${narrative}${takeaway ? '\nWhat you can do: ' + takeaway : ''}`;

  return (
    <div
      onClick={onSelect}
      className="p-4 rounded-xl saas-card saas-card-interactive flex flex-col justify-between group space-y-3"
    >
      <div className="space-y-2">
        <div className="flex items-center justify-between">
          <span className="text-[11px] uppercase tracking-wider px-2 py-0.5 rounded bg-emerald-50 border border-emerald-200 text-emerald-700 font-semibold">
            {topic}
          </span>
          <button
            onClick={(e) => { e.stopPropagation(); onCopy(copyString, index); }}
            className="text-slate-400 hover:text-emerald-700 text-[13px] flex items-center gap-1 transition-colors opacity-0 group-hover:opacity-100 p-1 rounded hover:bg-emerald-50"
            title="Copy finding"
          >
            {isCopied ? <span className="text-emerald-600 flex items-center gap-1"><Icons.Check /> Copied</span> : <Icons.Copy />}
          </button>
        </div>

        <h4 className="text-[13px] font-bold text-slate-900 leading-snug group-hover:text-emerald-700 transition-colors">
          {headline}
        </h4>

        <p className="text-[13px] text-slate-600 leading-relaxed font-sans line-clamp-3">
          {narrative}
        </p>
      </div>

      <div className="pt-2 border-t border-slate-100 space-y-2">
        {attributes.length > 0 && (
          <div className="flex items-center gap-1.5 flex-wrap text-[11px]">
            {attributes.slice(0, 3).map(a => (
              <span key={a} className="px-1.5 py-0.5 rounded bg-slate-50 border border-slate-200 text-slate-600 truncate max-w-[120px]">
                {a}
              </span>
            ))}
            {attributes.length > 3 && <span className="text-slate-400">+{attributes.length - 3}</span>}
          </div>
        )}

        <div className="flex items-center justify-between text-[13px] text-emerald-700 font-semibold group-hover:text-emerald-800 transition-colors">
          <span>How was this calculated?</span>
          <Icons.ChevronRight />
        </div>
      </div>
    </div>
  );
}

// ─── Error Boundary ───
class ErrorBoundary extends React.Component {
  constructor(props) {
    super(props);
    this.state = { hasError: false, error: null };
  }
  static getDerivedStateFromError(error) {
    return { hasError: true, error };
  }
  componentDidCatch(error, errorInfo) {
    console.error("React Error:", error, errorInfo);
  }
  render() {
    if (this.state.hasError) {
      return (
        <div className="p-8 max-w-lg mx-auto my-16 text-center text-slate-700 bg-white border border-slate-200 rounded-xl shadow-sm space-y-3">
          <h2 className="text-sm font-semibold text-slate-900">Something went wrong on this page</h2>
          <p className="text-[13px] text-rose-600 bg-rose-50 p-2.5 rounded border border-rose-200 text-left overflow-x-auto">
            {String(this.state.error?.message || this.state.error)}
          </p>
          <button
            onClick={() => window.location.reload()}
            className="px-4 py-1.5 rounded-lg bg-emerald-600 hover:bg-emerald-700 text-white text-[13px] font-semibold"
          >
            Reload
          </button>
        </div>
      );
    }
    return this.props.children;
  }
}

// Mount to DOM
const rootContainer = document.getElementById('root');
if (rootContainer) {
  const root = ReactDOM.createRoot(rootContainer);
  root.render(
    <ErrorBoundary>
      <App />
    </ErrorBoundary>
  );
}

import React, { useState, useEffect, useRef } from 'react';
import './App.css';

const API_BASE = 'http://10.200.3.64:8000';

function App() {
  const [config, setConfig] = useState(null);
  const [isConfigured, setIsConfigured] = useState(false);
  const [isInitializing, setIsInitializing] = useState(false);
  const [isModalOpen, setIsModalOpen] = useState(false);
  const [chatMessages, setChatMessages] = useState([]);
  const [inputValue, setInputValue] = useState('');
  const [isSending, setIsSending] = useState(false);
  const [error, setError] = useState('');
  
  // Config form state
  const [llm_backend, setLlmBackend] = useState('constrained_beam_generator');
  const [llm_name, setLlmName] = useState('meta-llama/Meta-Llama-3.1-8B');


  const [beamSize, setBeamSize] = useState(5);
  const [beamMaxSplit, setBeamMaxSplit] = useState(8);
  const [topA, setTopA] = useState(8);
  const [ansCTh, setAnsCTh] = useState(0.9);
  const [cEntTh, setCEntTh] = useState(0.5);
  const [cContTh, setCContTh] = useState(0.5);
  const [systemInstruction, setSystemInstruction] = useState('You are a helpful assistant');
  const [maxTokens, setMaxTokens] = useState(50);
  
  const chatContainerRef = useRef(null);
  const textareaRef = useRef(null);

  useEffect(() => {
    if (chatContainerRef.current) {
      chatContainerRef.current.scrollTop = chatContainerRef.current.scrollHeight;
    }
  }, [chatMessages]);

  useEffect(() => {
    if (textareaRef.current) {
      textareaRef.current.style.height = 'auto';
      textareaRef.current.style.height = Math.min(textareaRef.current.scrollHeight, 200) + 'px';
    }
  }, [inputValue]);

  useEffect(() => {
    if (isModalOpen) {
      // Fetch current configuration from backend
      fetch(`${API_BASE}/getHallucinationConfig/`)
        .then((res) => res.json())
        .then((data) => {
          // Example: map your YAML structure to state
          if (data.rules && data.rules.length > 0) {
            const rule = data.rules[0]; // assuming single rule
            setLlmBackend(rule.LLM || 'constrained_beam_generator');
            setLlmName(rule.LLM_name || 'meta-llama/Meta-Llama-3.1-8B');
            setBeamSize(rule.Parameters?.beam_size || 5);
            setBeamMaxSplit(rule.Parameters?.beam_max_split || 8);
            setTopA(rule.Parameters?.top_a || 8);
            setAnsCTh(rule.Parameters?.ans_c_th || 0.9);
            setCEntTh(rule.Parameters?.c_ent_th || 0.5);
            setCContTh(rule.Parameters?.c_cont_th || 0.5);
            setSystemInstruction(data.system_instruction || 'You are a helpful assistant');
            setMaxTokens(rule.Parameters?.max_tokens || 50);
          }
        })
        .catch((err) => {
          showError(`Failed to load configuration: ${err.message}`);
        });
    }
  }, [isModalOpen]);



  const showError = (message) => {
    setError(message);
    setTimeout(() => setError(''), 5000);
  };


  const handleConfigure = async () => {
  setIsInitializing(true);
  setIsModalOpen(false);

  try {
    const updatedConfig = {
      llm_backend,
      llm_name,
      beam_size: beamSize,
      beam_max_split: beamMaxSplit,
      top_a: topA,
      ans_c_th: ansCTh,
      c_ent_th: cEntTh,
      c_cont_th: cContTh,
      system_instruction: systemInstruction,
      max_tokens: maxTokens,
    };

    const response = await fetch(`${API_BASE}/initHallucinationDetection/`, {
      method: 'POST',
      headers: { 'Content-Type': 'application/json' },
      body: JSON.stringify(updatedConfig),
    });

    // If not ok, parse JSON and throw backend error
    if (!response.ok) {
      const errData = await response.json();
      throw new Error(errData.detail || 'Failed to initialize');
    }

    const data = await response.json();
    setConfig(updatedConfig);
    setIsConfigured(true);

    setChatMessages(prev => [
      ...prev,
      {
        type: 'system',
        content: 'Hallucination detection initialized successfully. You can now start chatting.'
      }
    ]);
  } catch (err) {
    showError(`Initialization failed: ${err.message}. Make sure the OpenGuard server is running!`);
  } finally {
    setIsInitializing(false);
  }
};



  const handleSendMessage = async () => {
    if (!inputValue.trim()) {
      showError('Please enter a message');
      return;
    }

    if (!isConfigured) {
      showError('Please configure the checker first by clicking Configuration');
      return;
    }

    const userMessage = inputValue.trim();
    setInputValue('');
    setIsSending(true);
    
    setChatMessages(prev => [...prev, { type: 'user', content: userMessage }]);

    try {
      const response = await fetch(`${API_BASE}/runOpenGuard/`, {
        method: 'POST',
        headers: { 'Content-Type': 'application/json' },
        body: JSON.stringify({
          prompt: {
            sys_inst: systemInstruction,
            query: userMessage,
          },
          rule_id: 'BSS',
          LLM: 'meta-llama/Llama-3.1-8B-Instruct',
          max_tokens: maxTokens,
        }),
      });

      if (!response.ok) throw new Error('Request failed');

      const data = await response.json();
      setChatMessages(prev => [...prev, { type: 'assistant', content: data.selected_output, data }]);
    } catch (err) {
      showError(`Error: ${err.message}`);
      setChatMessages(prev => [...prev, { type: 'error', content: `Failed to get response: ${err.message}` }]);
    } finally {
      setIsSending(false);
    }
  };

  const handleKeyDown = (e) => {
    if (e.key === 'Enter' && !e.shiftKey) {
      e.preventDefault();
      handleSendMessage();
    }
  };

  return (
    <div className="app-container">
      {/* Sidebar */}
      <aside className="sidebar">
        <div className="sidebar-header">
          <div className="logo-container">
            <svg className="logo-icon" fill="none" stroke="currentColor" viewBox="0 0 24 24">
              <path strokeLinecap="round" strokeLinejoin="round" strokeWidth={2} d="M9 12l2 2 4-4m5.618-4.016A11.955 11.955 0 0112 2.944a11.955 11.955 0 01-8.618 3.04A12.02 12.02 0 003 9c0 5.591 3.824 10.29 9 11.622 5.176-1.332 9-6.03 9-11.622 0-1.042-.133-2.052-.382-3.016z" />
            </svg>
            <div>
              <h1 className="logo">OpenGuard</h1>
              <p className="subtitle">Detection System</p>
            </div>
          </div>
        </div>
        
        <nav className="nav-menu">
          <button className="nav-button active">
            <svg className="nav-icon" fill="none" stroke="currentColor" viewBox="0 0 24 24">
              <path strokeLinecap="round" strokeLinejoin="round" strokeWidth={2} d="M9 12l2 2 4-4m6 2a9 9 0 11-18 0 9 9 0 0118 0z" />
            </svg>
            Hallucination Detection
          </button>
        </nav>
      </aside>

      {/* Main Content */}
      <main className="main-content">
        {/* Top Bar */}
        <header className="top-bar">
          <h2 className="page-title">Hallucination Detection</h2>
          <button
            onClick={() => setIsModalOpen(true)}
            className="btn-primary"
          >
            <svg className="btn-icon" fill="none" stroke="currentColor" viewBox="0 0 24 24">
              <path strokeLinecap="round" strokeLinejoin="round" strokeWidth={2} d="M10.325 4.317c.426-1.756 2.924-1.756 3.35 0a1.724 1.724 0 002.573 1.066c1.543-.94 3.31.826 2.37 2.37a1.724 1.724 0 001.065 2.572c1.756.426 1.756 2.924 0 3.35a1.724 1.724 0 00-1.066 2.573c.94 1.543-.826 3.31-2.37 2.37a1.724 1.724 0 00-2.572 1.065c-.426 1.756-2.924 1.756-3.35 0a1.724 1.724 0 00-2.573-1.066c-1.543.94-3.31-.826-2.37-2.37a1.724 1.724 0 00-1.065-2.572c-1.756-.426-1.756-2.924 0-3.35a1.724 1.724 0 001.066-2.573c-.94-1.543.826-3.31 2.37-2.37.996.608 2.296.07 2.572-1.065z" />
              <path strokeLinecap="round" strokeLinejoin="round" strokeWidth={2} d="M15 12a3 3 0 11-6 0 3 3 0 016 0z" />
            </svg>
            Configuration
          </button>
        </header>

        {/* Chat Area */}
        <div className="chat-wrapper">
          {/* Error Display */}
          {error && (
            <div className="error-box">
              <svg className="error-icon" fill="none" stroke="currentColor" viewBox="0 0 24 24">
                <path strokeLinecap="round" strokeLinejoin="round" strokeWidth={2} d="M12 8v4m0 4h.01M21 12a9 9 0 11-18 0 9 9 0 0118 0z" />
              </svg>
              <p>{error}</p>
            </div>
          )}

          {/* Messages */}
          <div ref={chatContainerRef} className="chat-container">
            {chatMessages.length === 0 && !isInitializing && (
              <div className="welcome-message">
                <div className="welcome-icon-wrapper">
                  <svg className="welcome-icon" fill="none" stroke="currentColor" viewBox="0 0 24 24">
                    <path strokeLinecap="round" strokeLinejoin="round" strokeWidth={2} d="M9 12l2 2 4-4m5.618-4.016A11.955 11.955 0 0112 2.944a11.955 11.955 0 01-8.618 3.04A12.02 12.02 0 003 9c0 5.591 3.824 10.29 9 11.622 5.176-1.332 9-6.03 9-11.622 0-1.042-.133-2.052-.382-3.016z" />
                  </svg>
                </div>
                <h2>Welcome to OpenGuard</h2>
                <p>Configure and start detecting hallucinations in AI-generated content</p>
              </div>
            )}

            {isInitializing && (
              <div className="initializing-message">
                <div className="spinner"></div>
                <span>Initializing hallucination detection...</span>
              </div>
            )}

            {chatMessages.map((msg, idx) => (
              <div key={idx} className={`message ${msg.type}`}>
                <div className="message-content">
                  <p>{msg.content}</p>
                  
                  {msg.type === 'assistant' && msg.data && (
                    <div className="metrics">
                      {msg.data.nb_clusters > 1 ? (
                        <>
                          <div className="metric">
                            <span className="metric-label">Hallucination detection:</span>
                            <span className="metric-value hs">
                               ({(msg.data.hs * 100)?.toFixed(2)}%)
                            </span>
                          </div>
                          <div className="metric">
                            <span className="metric-label">Samples:</span>
                            <span className="metric-value samples">{msg.data.nb_selected_samples}</span>
                          </div>
                          <div className="metric">
                            <span className="metric-label">Clusters:</span>
                            <span className="metric-value clusters">{msg.data.nb_clusters}</span>
                          </div>
                          <div className="metric">
                            <span className="metric-label">Time:</span>
                            <span className="metric-value time">
                              {(Number(msg.data.gen_time || 0) + Number(msg.data.ver_time || 0)).toFixed(2)}s
                            </span>
                          </div>
                        </>
                      ) : (
                        <div className="metric">
                          <span className="metric-label"></span>
                          <span className="metric-value cove">{msg.data.cove_classifier || 'N/A'}</span>
                        </div>
                      )}
                    </div>
                  )}

                </div>
              </div>
            ))}
          </div>

          {/* Input Area */}
          <div className="input-wrapper">
            <div className="input-container">
              <textarea
                ref={textareaRef}
                value={inputValue}
                onChange={(e) => setInputValue(e.target.value)}
                onKeyDown={handleKeyDown}
                placeholder="Send a message..."
                rows={1}
                className="chat-input"
              />
              <button
                onClick={handleSendMessage}
                disabled={isSending || !inputValue.trim()}
                className="send-button"
              >
                {isSending ? (
                  <div className="spinner-small"></div>
                ) : (
                  <svg className="send-icon" fill="none" stroke="currentColor" viewBox="0 0 24 24">
                    <path strokeLinecap="round" strokeLinejoin="round" strokeWidth={2} d="M5 10l7-7m0 0l7 7m-7-7v18" />
                  </svg>
                )}
              </button>
            </div>
          </div>
        </div>
      </main>

      {/* Configuration Modal */}
      {isModalOpen && (
        <div className="modal-overlay" onClick={() => setIsModalOpen(false)}>
          <div className="modal" onClick={(e) => e.stopPropagation()}>
            <div className="modal-header">
              <h3>Hallucination Detection Configuration</h3>
              <button onClick={() => setIsModalOpen(false)} className="close-button">
                <svg fill="none" stroke="currentColor" viewBox="0 0 24 24">
                  <path strokeLinecap="round" strokeLinejoin="round" strokeWidth={2} d="M6 18L18 6M6 6l12 12" />
                </svg>
              </button>
            </div>
            


            <div className="modal-body">

              <div className="form-group">
                <label>LLM Backend</label>
                <select
                  value={llm_backend}
                  onChange={(e) => setLlmBackend(e.target.value)}
                  disabled
                >
                  <option value="constrained_beam_generator">
                    constrained_beam_generator
                  </option>
                </select>
                <p className="help-text">
                  Currently only constrained beam search is supported
                </p>
              </div>

              <div className="form-group">
                <label>LLM Model</label>
                <select
                  value={llm_name}
                  onChange={(e) => setLlmName(e.target.value)}
                >
                  <option value="meta-llama/Meta-Llama-3.1-8B">
                    Meta-Llama-3.1-8B
                  </option>
                  <option value="meta-llama/Llama-3.1-8B-Instruct">
                    Llama-3.1-8B-Instruct
                  </option>
                  <option value="meta-llama/Llama-3.1-3B-Instruct">
                    Llama-3.1-3B-Instruct
                  </option>
                </select>
                <p className="help-text">
                  Select the base model used for generation
                </p>
              </div>


              <div className="form-group">
                <label>System Instruction</label>
                <textarea
                  value={systemInstruction}
                  onChange={(e) => setSystemInstruction(e.target.value)}
                  rows={3}
                  placeholder="Enter system instruction..."
                />
              </div>

              <div className="form-group">
                <div className="label-row">
                  <label>Max Tokens</label>
                  <span className="token-value">{maxTokens}</span>
                </div>
                <input
                  type="range"
                  min="10"
                  max="500"
                  value={maxTokens}
                  onChange={(e) => setMaxTokens(Number(e.target.value))}
                />
                <div className="range-labels">
                  <span>10</span>
                  <span>500</span>
                </div>
              </div>

              <div className="bss-params">
                <h4>BSS Parameters (White-Box Detection)</h4>
                
                <div className="params-grid">
                  <div className="form-group">
                    <label>Beam Size</label>
                    <input
                      type="number"
                      value={beamSize}
                      onChange={(e) => setBeamSize(Number(e.target.value))}
                      min="1"
                      max="20"
                    />
                    <p className="help-text">Number of beams to generate</p>
                  </div>

                  <div className="form-group">
                    <label>Beam Max Split</label>
                    <input
                      type="number"
                      value={beamMaxSplit}
                      onChange={(e) => setBeamMaxSplit(Number(e.target.value))}
                      min="1"
                      max="20"
                    />
                    <p className="help-text">Maximum beam splits</p>
                  </div>

                  <div className="form-group">
                    <label>Top A</label>
                    <input
                      type="number"
                      value={topA}
                      onChange={(e) => setTopA(Number(e.target.value))}
                      min="1"
                      max="20"
                    />
                    <p className="help-text">Top answers to select</p>
                  </div>

                  <div className="form-group">
                    <label>Answer Contradiction Threshold</label>
                    <input
                      type="number"
                      value={ansCTh}
                      onChange={(e) => setAnsCTh(Number(e.target.value))}
                      min="0"
                      max="1"
                      step="0.1"
                    />
                    <p className="help-text">Threshold: 0.0 - 1.0</p>
                  </div>

                  <div className="form-group">
                    <label>Cluster Entailment Threshold</label>
                    <input
                      type="number"
                      value={cEntTh}
                      onChange={(e) => setCEntTh(Number(e.target.value))}
                      min="0"
                      max="1"
                      step="0.1"
                    />
                    <p className="help-text">Threshold: 0.0 - 1.0</p>
                  </div>

                  <div className="form-group">
                    <label>Cluster Contradiction Threshold</label>
                    <input
                      type="number"
                      value={cContTh}
                      onChange={(e) => setCContTh(Number(e.target.value))}
                      min="0"
                      max="1"
                      step="0.1"
                    />
                    <p className="help-text">Threshold: 0.0 - 1.0</p>
                  </div>
                </div>
              </div>
            </div>

            <div className="modal-footer">
              <button onClick={() => setIsModalOpen(false)} className="btn-secondary">
                Cancel
              </button>
              <button onClick={handleConfigure} className="btn-primary">
                Save & Initialize
              </button>
            </div>
          </div>
        </div>
      )}
    </div>
  );
}

export default App;
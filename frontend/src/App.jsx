import React, { useState, useEffect } from 'react';
import axios from 'axios';
import { Stethoscope, Upload, Play, RefreshCw, FileText, CheckCircle, AlertTriangle, ArrowLeft, Sparkles, Plus, Activity, User, ShieldCheck } from 'lucide-react';

import Navbar from './components/Navbar';
import DashboardOverview from './components/DashboardOverview';
import ModalityViewer from './components/ModalityViewer';
import MultimodalSummaryCard from './components/MultimodalSummaryCard';
import ReportEditorAndApproval from './components/ReportEditorAndApproval';
import SampleCaseLoader, { SAMPLE_CASES } from './components/SampleCaseLoader';
import DatasetManagement from './components/DatasetManagement';
import NewExaminationModal from './components/NewExaminationModal';
import ErrorBoundary from './components/ErrorBoundary';
import LoginModal from './components/LoginModal';
import PhysicianReviewChecklist from './components/PhysicianReviewChecklist';
import ModalityBadges from './components/ModalityBadges';
import { Badge } from './components/ui/badge';
import { Button } from './components/ui/button';
import { Card } from './components/ui/card';
import { installAxiosAuth, getUser } from './auth';

installAxiosAuth(axios);

export default function App() {
  const [activeTab, setActiveTab] = useState('dashboard');
  const [patients, setPatients] = useState([]);
  const [examinations, setExaminations] = useState([]);
  const [selectedExam, setSelectedExam] = useState(null);
  const [llmInfo, setLlmInfo] = useState(null);
  const [isRefreshing, setIsRefreshing] = useState(false);
  const [isModalOpen, setIsModalOpen] = useState(false);
  const [isGeneratingReport, setIsGeneratingReport] = useState(false);
  const [isLoadingCase, setIsLoadingCase] = useState(false);
  const [uploadingModality, setUploadingModality] = useState(null);
  const [loginOpen, setLoginOpen] = useState(false);
  const [user, setUser] = useState(() => getUser());
  const [healthInfo, setHealthInfo] = useState(null);

  // Load initial patients, examinations & LLM model metadata
  const fetchData = async () => {
    setIsRefreshing(true);
    try {
      const [pRes, eRes, lRes, hRes] = await Promise.allSettled([
        axios.get('/api/patients/'),
        axios.get('/api/examinations/'),
        axios.get('/api/llm/model-info'),
        axios.get('/api/health')
      ]);

      if (pRes.status === 'fulfilled') setPatients(pRes.value.data);
      if (eRes.status === 'fulfilled') {
        const exams = eRes.value.data;
        setExaminations(exams);
        if (selectedExam) {
          const updated = exams.find(e => e.id === selectedExam.id);
          if (updated) setSelectedExam(updated);
        } else if (exams.length > 0 && !selectedExam) {
          setSelectedExam(exams[0]);
        }
      }
      if (lRes.status === 'fulfilled') {
        setLlmInfo(lRes.value.data);
      }
      if (hRes.status === 'fulfilled') {
        setHealthInfo(hRes.value.data);
      }
    } catch (err) {
      console.error('Error fetching clinical data:', err);
    } finally {
      setIsRefreshing(false);
    }
  };

  useEffect(() => {
    fetchData();
  }, []);

  // When user selects an examination from dashboard or list
  const handleSelectExam = (exam) => {
    setSelectedExam(exam);
    setActiveTab('workstation');
  };

  // Generate preliminary clinical report
  const handleGenerateReport = async () => {
    if (!selectedExam) return;
    setIsGeneratingReport(true);
    try {
      const res = await axios.post(`/api/examinations/${selectedExam.id}/generate-report`);
      await fetchData();
      const updatedExam = { ...selectedExam, report: res.data };
      setSelectedExam(updatedExam);
    } catch (err) {
      alert('Report generation failed: ' + (err.response?.data?.detail || err.message));
    } finally {
      setIsGeneratingReport(false);
    }
  };

  // Handle file upload for a modality
  const handleFileUpload = async (modality, file) => {
    if (!selectedExam || !file) return;
    setUploadingModality(modality);

    const formData = new FormData();
    formData.append('modality', modality);
    formData.append('file', file);

    try {
      await axios.post(`/api/examinations/${selectedExam.id}/upload-modality`, formData, {
        headers: { 'Content-Type': 'multipart/form-data' }
      });
      await fetchData();
    } catch (err) {
      alert(`Upload failed for ${modality}: ` + (err.response?.data?.detail || err.message));
    } finally {
      setUploadingModality(null);
    }
  };


  const handleMriMultimodalUpload = async (fileMap) => {
    if (!selectedExam) return;
    setUploadingModality('mri');
    const formData = new FormData();
    Object.entries(fileMap).forEach(([k, f]) => {
      if (f) formData.append(k, f);
    });
    try {
      await axios.post(`/api/examinations/${selectedExam.id}/upload-mri-multimodal`, formData, {
        headers: { 'Content-Type': 'multipart/form-data' },
      });
      await fetchData();
    } catch (err) {
      alert('Multi-modal MRI upload failed: ' + (err.response?.data?.detail || err.message));
    } finally {
      setUploadingModality(null);
    }
  };

  // Load sample demonstration case using real clinical files and genuine AI pipelines
  const handleLoadSampleCase = async (caseConfig) => {
    setIsLoadingCase(true);
    try {
      const res = await axios.post(`/api/examinations/demo/load-case/${caseConfig.id}`);
      await fetchData();
      setSelectedExam(res.data);
      setActiveTab('workstation');
    } catch (err) {
      alert('Error launching sample case: ' + (err.response?.data?.detail || err.message));
    } finally {
      setIsLoadingCase(false);
    }
  };

  // Convert modality results array to key-value map
  const modalityMap = {};
  if (selectedExam && selectedExam.modality_results) {
    selectedExam.modality_results.forEach(r => {
      modalityMap[r.modality] = r.findings_json;
    });
  }

  // Derive multimodal summary from report qa or fallback
  const multimodalSummary = selectedExam?.report?.qa_validation_json?.multimodal_summary || {
    correlations: selectedExam?.report?.impression_text
      ? [{
          category: 'Clinical Synthesis',
          modalities: selectedExam?.modality_types || [],
          observation: selectedExam?.report?.impression_text
            ? String(selectedExam.report.impression_text).split('\n')[0]
            : ''
        }]
      : [],
    discordances: [],
    risk_level: 'Moderate'
  };

  return (
    <div className="min-h-screen bg-slate-950 text-slate-100 flex flex-col font-sans selection:bg-cyan-500/30 selection:text-cyan-200">
      <Navbar
        activeTab={activeTab}
        setActiveTab={setActiveTab}
        onRefresh={fetchData}
        isRefreshing={isRefreshing}
        llmInfo={llmInfo}
       onLoginClick={() => setLoginOpen(true)} user={user} setUser={setUser} />

      <main className="flex-1 max-w-7xl w-full mx-auto p-4 sm:p-6 lg:p-8 space-y-6">
        {activeTab === 'dashboard' && (
          <ErrorBoundary title="Dashboard Interface Notice">
            <div className="px-4 pt-3 max-w-7xl mx-auto w-full">
          <ModalityBadges health={healthInfo} />
        </div>
        <DashboardOverview
              examinations={examinations}
              patients={patients}
              onSelectExam={handleSelectExam}
              onNewExamClick={() => setIsModalOpen(true)}
              llmInfo={llmInfo}
            />
          </ErrorBoundary>
        )}

        {activeTab === 'samples' && (
          <ErrorBoundary title="Clinical Cases Interface Notice">
            <SampleCaseLoader
              onLoadCase={handleLoadSampleCase}
              isLoadingCase={isLoadingCase}
            />
          </ErrorBoundary>
        )}

        {activeTab === 'datasets' && (
          <ErrorBoundary title="Dataset Management Interface Notice">
            <DatasetManagement />
          </ErrorBoundary>
        )}

        {activeTab === 'workstation' && (
          <ErrorBoundary title="Diagnostic Workstation Notice">
            {!selectedExam ? (
              <Card className="p-12 text-center text-slate-400 space-y-4 border-slate-850 shadow-2xl">
                <Stethoscope className="w-12 h-12 mx-auto text-slate-600 animate-pulse" />
                <h3 className="text-lg font-bold text-slate-200">No Clinical Examination Selected</h3>
                <p className="text-xs text-slate-400 max-w-sm mx-auto">
                  Please select an active examination from the Dashboard table, create a new examination session, or launch a study from the Clinical Cases tab.
                </p>
                <div className="flex items-center justify-center gap-3 pt-2">
                  <Button variant="default" size="sm" onClick={() => setActiveTab('dashboard')}>
                    View Active Dashboard
                  </Button>
                  <Button variant="secondary" size="sm" onClick={() => setActiveTab('samples')}>
                    Explore Clinical Cases
                  </Button>
                </div>
              </Card>
            ) : (
              <div className="space-y-6">
                {/* Top Examination Ribbon */}
                <Card className="p-5 sm:p-6 flex flex-col md:flex-row md:items-center justify-between gap-4 border-slate-850 shadow-2xl">
                  <div className="flex items-center space-x-4">
                    <Button
                      variant="secondary"
                      size="sm"
                      onClick={() => setActiveTab('dashboard')}
                      title="Back to Dashboard"
                      className="p-2.5 rounded-xl cursor-pointer"
                    >
                      <ArrowLeft className="w-4 h-4 text-slate-300" />
                    </Button>
                    <div>
                      <div className="flex items-center gap-2.5 flex-wrap">
                        <h2 className="text-xl sm:text-2xl font-extrabold text-white tracking-tight">
                          {selectedExam?.patient?.full_name || 'Select Clinical Patient'}
                        </h2>
                        <Badge variant="primary" className="font-mono text-xs">
                          {selectedExam?.patient?.mrn || 'MRN-PENDING'}
                        </Badge>
                        <span className="text-xs text-slate-400 font-medium">
                          {selectedExam?.patient?.age ? `${selectedExam.patient.age} yrs` : 'Age N/A'} • {selectedExam?.patient?.gender || 'N/A'}
                        </span>
                      </div>
                      <p className="text-xs text-slate-400 mt-1">
                        Indication: <span className="text-slate-200 font-semibold">{selectedExam?.clinical_indication || 'Clinical Checkup'}</span>
                      </p>
                    </div>
                  </div>

                  <div className="flex items-center space-x-3 self-start md:self-auto">
                    <Button
                      variant="default"
                      size="md"
                      onClick={handleGenerateReport}
                      disabled={isGeneratingReport || !selectedExam}
                      isLoading={isGeneratingReport}
                      className="cursor-pointer font-bold"
                    >
                      <RefreshCw className={`w-4 h-4 ${isGeneratingReport ? 'animate-spin' : ''}`} />
                      <span>{isGeneratingReport ? 'Synthesizing AI Report...' : 'Re-synthesize AI Report'}</span>
                    </Button>
                  </div>
                </Card>

                {/* Workstation Grid: 7 Cols Modalities / 5 Cols Report */}
                <div className="grid grid-cols-1 lg:grid-cols-12 gap-6 items-start">
                  {/* Left Column: Visualizers & Synthesis */}
                  <div className="lg:col-span-7 space-y-6">
                    <ModalityViewer modalityResults={modalityMap} />

                    <MultimodalSummaryCard multimodalSummary={multimodalSummary} />


                    <Card className="p-4 text-xs border-slate-850 space-y-2">
                      <div className="font-medium text-slate-300">Multi-modal MRI (BraTS: T1c / T1 / T2 / FLAIR)</div>
                      <div className="grid grid-cols-2 sm:grid-cols-4 gap-2">
                        {['t1c','t1','t2','flair'].map((ch) => (
                          <label key={ch} className="border border-slate-700 rounded-lg px-2 py-1.5 cursor-pointer hover:bg-slate-800">
                            <span className="uppercase text-[10px] text-slate-400">{ch}</span>
                            <input type="file" className="block w-full text-[10px] mt-1" accept=".nii,.nii.gz,.png,.jpg,.jpeg,.dcm"
                              onChange={(e) => {
                                const f = e.target.files?.[0];
                                if (!f) return;
                                window.__mriCh = window.__mriCh || {};
                                window.__mriCh[ch] = f;
                              }} />
                          </label>
                        ))}
                      </div>
                      <Button size="sm" disabled={uploadingModality==='mri'} onClick={() => handleMriMultimodalUpload(window.__mriCh || {})}>
                        Run BraTS multi-modal MRI
                      </Button>
                    </Card>

                    {/* Quick Upload Diagnostic Modality Strip */}
                    <Card className="p-4.5 flex flex-col sm:flex-row sm:items-center justify-between gap-3 text-xs border-slate-850">
                      <span className="text-slate-300 font-medium">Ingest Additional Modality to Examination:</span>
                      <div className="flex items-center gap-2 flex-wrap">
                        {['xray', 'mri', 'ecg', 'lab'].map((mod) => {
                          const accept =
                            mod === 'mri'
                              ? '.nii,.nii.gz,.png,.jpg,.jpeg,.dcm,application/gzip'
                              : mod === 'xray'
                              ? '.png,.jpg,.jpeg,.dcm'
                              : mod === 'ecg'
                              ? '.csv,.txt,.dat'
                              : '.pdf,.png,.jpg,.jpeg,.csv';
                          return (
                          <label
                            key={mod}
                            title={mod === 'mri' ? 'MRI: PNG/JPG or multi-modal NIfTI (.nii/.nii.gz) — BraTS best with 4-channel volumes' : undefined}
                            className={`px-3 py-1.5 rounded-xl border text-[11px] font-bold uppercase tracking-wider transition-all cursor-pointer select-none ${
                              uploadingModality === mod
                                ? 'bg-cyan-500 text-slate-950 border-cyan-400 shadow-md shadow-cyan-500/30'
                                : 'bg-slate-900 hover:bg-slate-800 text-slate-300 border-slate-750 hover:text-white'
                            }`}
                          >
                            <input
                              type="file"
                              className="hidden"
                              accept={accept}
                              onChange={(e) => {
                                if (e.target.files?.[0]) {
                                  handleFileUpload(mod, e.target.files[0]);
                                }
                              }}
                            />
                            + {mod}
                          </label>
                          );
                        })}
                        <span className="text-[10px] text-slate-500 w-full sm:w-auto">
                          MRI accepts NIfTI (.nii/.nii.gz) for multi-modal BraTS path
                        </span>
                      </div>
                    </Card>
                  </div>

                  {/* Right Column: Clinical Report & Doctor Sign-Off */}
                  <div className="lg:col-span-5 space-y-6">
                    <PhysicianReviewChecklist
                      examinationId={selectedExam?.id}
                      reportId={selectedExam?.report?.id}
                    />
                    <ReportEditorAndApproval
                      report={selectedExam?.report}
                      llmInfo={llmInfo}
                      onReportUpdated={(updatedReport) => {
                        setSelectedExam(prev => ({ ...prev, report: updatedReport }));
                        fetchData();
                      }}
                    />
                  </div>
                </div>
              </div>
            )}
          </ErrorBoundary>
        )}
      </main>

      {/* New Exam Modal */}
      <LoginModal open={loginOpen} onClose={() => setLoginOpen(false)} onLoggedIn={setUser} />
      <NewExaminationModal
        isOpen={isModalOpen}
        onClose={() => setIsModalOpen(false)}
        patients={patients}
        onExamCreated={(newExam) => {
          fetchData();
          setSelectedExam(newExam);
          setActiveTab('workstation');
        }}
      />
    </div>
  );
}

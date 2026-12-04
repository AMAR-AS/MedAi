import React from 'react';
import { Users, CheckCircle2, AlertTriangle, ArrowRight, Activity, Plus, Layers, Brain, Heart, FileSpreadsheet, Sparkles, Cpu } from 'lucide-react';
import { Card, CardContent } from './ui/card';
import { Badge } from './ui/badge';
import { Button } from './ui/button';

export default function DashboardOverview({
  examinations,
  patients,
  onSelectExam,
  onNewExamClick,
  llmInfo
}) {
  const pendingCount = examinations.filter(e => e.report && e.report.status === 'DRAFT').length;
  const approvedCount = examinations.filter(e => e.report && e.report.status === 'APPROVED').length;

  const getModalityIcon = (m) => {
    switch (String(m || '').toLowerCase()) {
      case 'xray':
        return <Layers className="w-3.5 h-3.5 text-blue-400" title="Chest X-Ray" />;
      case 'mri':
        return <Brain className="w-3.5 h-3.5 text-purple-400" title="Brain MRI" />;
      case 'ecg':
        return <Heart className="w-3.5 h-3.5 text-rose-400" title="12-Lead ECG" />;
      case 'lab':
        return <FileSpreadsheet className="w-3.5 h-3.5 text-emerald-400" title="Clinical Laboratory" />;
      default:
        return <Activity className="w-3.5 h-3.5 text-slate-400" />;
    }
  };

  return (
    <div className="space-y-6">
      {/* Top Banner / Welcome */}
      <div className="relative overflow-hidden bg-gradient-to-r from-slate-900 via-slate-900 to-slate-950 border border-slate-800 p-6 sm:p-8 rounded-3xl shadow-2xl">
        <div className="absolute top-0 right-0 w-96 h-96 bg-cyan-500/10 rounded-full blur-3xl pointer-events-none"></div>
        <div className="relative z-10 flex flex-col md:flex-row md:items-center justify-between gap-6">
          <div className="space-y-2 max-w-2xl">
            <div className="inline-flex items-center gap-2 px-3 py-1 rounded-full bg-cyan-950/80 border border-cyan-800/80 text-cyan-300 text-xs font-semibold">
              <Sparkles className="w-3.5 h-3.5 text-cyan-400" />
              <span>Multimodal AI Clinical Reasoning Active</span>
            </div>
            <h1 className="text-2xl sm:text-3xl font-extrabold text-white tracking-tight">
              Clinical Diagnostic Command Center
            </h1>
            <p className="text-sm text-slate-400 leading-relaxed">
              Real-time deep learning triage across Chest Radiography (DenseNet-121), Neuro-Oncology (BraTS U-Net), Cardiology (PTB-XL 1D-ResNet), Optical Character Recognition (EasyOCR), and Evidence-Grounded Synthesis via Fine-Tuned Qwen3-4B (QLoRA, Tesla T4).
            </p>
          </div>

          <Button
            onClick={onNewExamClick}
            size="lg"
            className="self-start md:self-auto cursor-pointer"
          >
            <Plus className="w-5 h-5" />
            <span>New Examination</span>
          </Button>
        </div>
      </div>

      {/* Metrics Row */}
      <div className="grid grid-cols-1 sm:grid-cols-2 lg:grid-cols-4 gap-4">
        <Card className="hover:border-slate-700/80 transition-all duration-200">
          <CardContent className="p-5 flex flex-col justify-between h-full">
            <div className="flex items-center justify-between">
              <span className="text-xs uppercase font-bold tracking-wider text-slate-400">Total Patients</span>
              <div className="w-9 h-9 rounded-xl bg-blue-950/60 border border-blue-800/60 flex items-center justify-center">
                <Users className="w-4 h-4 text-blue-400" />
              </div>
            </div>
            <div className="mt-4">
              <div className="text-3xl font-extrabold text-white tracking-tight">{patients.length}</div>
              <p className="text-xs text-slate-500 mt-1 font-medium">Registered hospital MRNs</p>
            </div>
          </CardContent>
        </Card>

        <Card className="hover:border-slate-700/80 transition-all duration-200">
          <CardContent className="p-5 flex flex-col justify-between h-full">
            <div className="flex items-center justify-between">
              <span className="text-xs uppercase font-bold tracking-wider text-slate-400">Examinations</span>
              <div className="w-9 h-9 rounded-xl bg-cyan-950/60 border border-cyan-800/60 flex items-center justify-center">
                <Activity className="w-4 h-4 text-cyan-400" />
              </div>
            </div>
            <div className="mt-4">
              <div className="text-3xl font-extrabold text-white tracking-tight">{examinations.length}</div>
              <p className="text-xs text-slate-500 mt-1 font-medium">Multimodal diagnostic sessions</p>
            </div>
          </CardContent>
        </Card>

        <Card className="hover:border-slate-700/80 transition-all duration-200 border-amber-900/40 bg-amber-950/10">
          <CardContent className="p-5 flex flex-col justify-between h-full">
            <div className="flex items-center justify-between">
              <span className="text-xs uppercase font-bold tracking-wider text-amber-400">Awaiting Physician Review</span>
              <div className="w-9 h-9 rounded-xl bg-amber-950/80 border border-amber-800/80 flex items-center justify-center">
                <AlertTriangle className="w-4 h-4 text-amber-400" />
              </div>
            </div>
            <div className="mt-4">
              <div className="text-3xl font-extrabold text-amber-400 tracking-tight">{pendingCount}</div>
              <p className="text-xs text-slate-500 mt-1 font-medium">Preliminary AI drafts pending sign-off</p>
            </div>
          </CardContent>
        </Card>

        <Card className="hover:border-slate-700/80 transition-all duration-200 border-emerald-900/40 bg-emerald-950/10">
          <CardContent className="p-5 flex flex-col justify-between h-full">
            <div className="flex items-center justify-between">
              <span className="text-xs uppercase font-bold tracking-wider text-emerald-400">Approved Reports</span>
              <div className="w-9 h-9 rounded-xl bg-emerald-950/80 border border-emerald-800/80 flex items-center justify-center">
                <CheckCircle2 className="w-4 h-4 text-emerald-400" />
              </div>
            </div>
            <div className="mt-4">
              <div className="text-3xl font-extrabold text-emerald-400 tracking-tight">{approvedCount}</div>
              <p className="text-xs text-slate-500 mt-1 font-medium">Electronically signed & sealed</p>
            </div>
          </CardContent>
        </Card>
      </div>

      {/* Multimodal AI Models & Fine-Tuned LLM Subsystem Fleet */}
      <Card className="p-5 sm:p-6 bg-gradient-to-r from-slate-900/90 via-slate-900 to-slate-950 border-slate-800 shadow-xl space-y-4">
        <div className="flex flex-col sm:flex-row sm:items-center justify-between gap-3 border-b border-slate-800/80 pb-3">
          <div className="flex items-center space-x-2.5">
            <div className="w-8 h-8 rounded-xl bg-cyan-950/80 border border-cyan-800/80 flex items-center justify-center">
              <Cpu className="w-4 h-4 text-cyan-400" />
            </div>
            <div>
              <h3 className="text-sm font-bold text-white tracking-tight flex items-center gap-2">
                <span>Integrated Diagnostic AI Fleet & Fine-Tuned LLM</span>
                <Badge variant="primary" className="font-mono text-[10px] py-0 px-1.5">
                  5 Models Active
                </Badge>
              </h3>
              <p className="text-[11px] text-slate-400">
                End-to-end multimodal perception pipelines feeding fine-tuned generative clinical reasoning
              </p>
            </div>
          </div>

          <div className="flex items-center gap-2 text-xs font-mono text-emerald-400">
            <span className="w-2 h-2 rounded-full bg-emerald-400 animate-pulse"></span>
            <span>All Systems Operational</span>
          </div>
        </div>

        <div className="grid grid-cols-1 md:grid-cols-2 lg:grid-cols-5 gap-3">
          {/* 1. CXR */}
          <div className="bg-slate-950/80 border border-slate-800/80 rounded-xl p-3 space-y-1.5">
            <div className="flex items-center justify-between text-xs">
              <span className="font-bold text-slate-200 flex items-center gap-1.5">
                <Layers className="w-3.5 h-3.5 text-blue-400" />
                <span>Chest X-Ray</span>
              </span>
              <span className="text-[10px] font-mono text-cyan-400">DenseNet-121</span>
            </div>
            <p className="text-[10px] text-slate-400">TorchXRayVision • 18 Pathologies + Grad-CAM</p>
          </div>

          {/* 2. Brain MRI */}
          <div className="bg-slate-950/80 border border-slate-800/80 rounded-xl p-3 space-y-1.5">
            <div className="flex items-center justify-between text-xs">
              <span className="font-bold text-slate-200 flex items-center gap-1.5">
                <Brain className="w-3.5 h-3.5 text-purple-400" />
                <span>Brain MRI</span>
              </span>
              <span className="text-[10px] font-mono text-purple-400">BraTS U-Net</span>
            </div>
            <p className="text-[10px] text-slate-400">MONAI 3D • Volumetric Lesion Segmentation</p>
          </div>

          {/* 3. ECG */}
          <div className="bg-slate-950/80 border border-slate-800/80 rounded-xl p-3 space-y-1.5">
            <div className="flex items-center justify-between text-xs">
              <span className="font-bold text-slate-200 flex items-center gap-1.5">
                <Heart className="w-3.5 h-3.5 text-rose-400" />
                <span>12-Lead ECG</span>
              </span>
              <span className="text-[10px] font-mono text-rose-400">1D-ResNet</span>
            </div>
            <p className="text-[10px] text-slate-400">PTB-XL • Pan-Tompkins QRS & Rhythm Triage</p>
          </div>

          {/* 4. Lab OCR */}
          <div className="bg-slate-950/80 border border-slate-800/80 rounded-xl p-3 space-y-1.5">
            <div className="flex items-center justify-between text-xs">
              <span className="font-bold text-slate-200 flex items-center gap-1.5">
                <FileSpreadsheet className="w-3.5 h-3.5 text-emerald-400" />
                <span>Laboratory</span>
              </span>
              <span className="text-[10px] font-mono text-emerald-400">EasyOCR-CRNN</span>
            </div>
            <p className="text-[10px] text-slate-400">Synthea Panel Extraction & Reference Parsing</p>
          </div>

          {/* 5. Clinical LLM */}
          <div className="bg-cyan-950/30 border border-cyan-800/60 rounded-xl p-3 space-y-1.5 shadow-sm">
            <div className="flex items-center justify-between text-xs">
              <span className="font-bold text-cyan-200 flex items-center gap-1.5">
                <Sparkles className="w-3.5 h-3.5 text-cyan-400" />
                <span>Report LLM</span>
              </span>
              <span className="text-[10px] font-mono text-emerald-400 font-semibold">QLoRA v1.0</span>
            </div>
            <p className="text-[10px] text-slate-300">
              {llmInfo?.base_model || 'Qwen3-4B'} + {llmInfo?.adapter_name || 'medreport-adapter'}
            </p>
            <div className="flex items-center justify-between text-[9px] font-mono text-slate-400 pt-0.5 border-t border-cyan-900/40">
              <span>{llmInfo?.training_hardware || 'Tesla T4'}</span>
              <span className="text-cyan-300">Loss: {llmInfo?.training_loss || '2.99'}</span>
            </div>
          </div>
        </div>
      </Card>

      {/* Recent Examinations Table */}
      <Card className="overflow-hidden">
        <div className="p-5 sm:p-6 border-b border-slate-800 flex flex-col sm:flex-row sm:items-center justify-between gap-3">
          <div>
            <h2 className="text-lg font-bold text-white tracking-tight">Active Clinical Examinations</h2>
            <p className="text-xs text-slate-400 mt-0.5">Click any examination row to launch the Diagnostic Workstation</p>
          </div>
          <Badge variant="secondary" className="self-start sm:self-auto font-mono text-xs">
            {examinations.length} Total Sessions
          </Badge>
        </div>

        {examinations.length === 0 ? (
          <div className="p-12 text-center text-slate-400 space-y-3">
            <Activity className="w-12 h-12 mx-auto text-slate-600 animate-pulse" />
            <p className="text-base font-semibold text-slate-300">No clinical examinations active.</p>
            <p className="text-xs text-slate-500 max-w-sm mx-auto">
              Click "New Examination" above or visit the "Clinical Cases" tab to load pre-configured research studies.
            </p>
          </div>
        ) : (
          <div className="overflow-x-auto">
            <table className="w-full text-left text-sm text-slate-300">
              <thead className="bg-slate-950/90 text-[11px] uppercase tracking-wider text-slate-400 border-b border-slate-800">
                <tr>
                  <th className="px-6 py-4 font-bold">Patient Details</th>
                  <th className="px-6 py-4 font-bold">Indication & Clinical Context</th>
                  <th className="px-6 py-4 font-bold">Modalities</th>
                  <th className="px-6 py-4 font-bold">Report Status</th>
                  <th className="px-6 py-4 font-bold text-right">Workstation</th>
                </tr>
              </thead>
              <tbody className="divide-y divide-slate-800/70">
                {examinations.map((exam) => {
                  const patient = exam.patient || {};
                  const isApproved = exam.report && exam.report.status === 'APPROVED';
                  const isDraft = exam.report && exam.report.status === 'DRAFT';
                  const mods = exam.modality_types || [];

                  return (
                    <tr
                      key={exam.id}
                      onClick={() => onSelectExam(exam)}
                      className="hover:bg-slate-850/80 transition-colors cursor-pointer group"
                    >
                      <td className="px-6 py-4">
                        <div className="font-bold text-white group-hover:text-cyan-300 transition-colors">
                          {patient.full_name || 'Anonymous Patient'}
                        </div>
                        <div className="flex items-center gap-2 mt-0.5 text-xs text-slate-400">
                          <span className="font-mono text-cyan-400/90 font-medium">{patient.mrn || 'MRN-PENDING'}</span>
                          <span>•</span>
                          <span>{patient.age ? `${patient.age}y` : 'Age N/A'} / {patient.gender || 'N/A'}</span>
                        </div>
                      </td>

                      <td className="px-6 py-4 max-w-xs truncate">
                        <span className="text-slate-200 font-medium">{exam.clinical_indication || 'Routine checkup'}</span>
                        <div className="text-[11px] text-slate-500 mt-0.5 truncate">{exam.notes || 'No notes'}</div>
                      </td>

                      <td className="px-6 py-4">
                        <div className="flex items-center gap-1.5 flex-wrap">
                          {mods.map((m) => (
                            <span
                              key={m}
                              className="inline-flex items-center gap-1 px-2 py-0.5 rounded-lg bg-slate-950 border border-slate-800 text-[11px] font-mono text-slate-300"
                            >
                              {getModalityIcon(m)}
                              <span className="uppercase">{m}</span>
                            </span>
                          ))}
                        </div>
                      </td>

                      <td className="px-6 py-4">
                        {isApproved ? (
                          <Badge variant="success" className="gap-1.5">
                            <CheckCircle2 className="w-3 h-3 text-emerald-400" />
                            <span>Approved (v{exam.report.version})</span>
                          </Badge>
                        ) : isDraft ? (
                          <Badge variant="warning" className="gap-1.5">
                            <AlertTriangle className="w-3 h-3 text-amber-400" />
                            <span>AI Draft Pending Review</span>
                          </Badge>
                        ) : (
                          <Badge variant="outline" className="text-slate-400">
                            Awaiting Inference
                          </Badge>
                        )}
                      </td>

                      <td className="px-6 py-4 text-right">
                        <button
                          onClick={(e) => {
                            e.stopPropagation();
                            onSelectExam(exam);
                          }}
                          className="inline-flex items-center gap-1 text-xs font-bold text-cyan-400 hover:text-cyan-300 bg-cyan-950/60 hover:bg-cyan-900/60 px-3 py-1.5 rounded-lg border border-cyan-800/80 transition-all cursor-pointer"
                        >
                          <span>Launch</span>
                          <ArrowRight className="w-3.5 h-3.5 group-hover:translate-x-0.5 transition-transform" />
                        </button>
                      </td>
                    </tr>
                  );
                })}
              </tbody>
            </table>
          </div>
        )}
      </Card>
    </div>
  );
}

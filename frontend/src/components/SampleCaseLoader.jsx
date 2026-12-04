import React, { useState } from 'react';
import { User, Activity, Brain, Heart, FileSpreadsheet, Play, CheckCircle, Sparkles, ArrowRight } from 'lucide-react';
import { Card } from './ui/card';
import { Badge } from './ui/badge';
import { Button } from './ui/button';

export const SAMPLE_CASES = [
  {
    id: 'case_01',
    mrn: 'NIH-00027426',
    patient_name: 'NIH Clinical Center — Patient 27426',
    age: 58,
    gender: 'F',
    history: 'Authentic de-identified thoracic radiograph from NIH Clinical Center (ChestX-ray14).',
    indication: 'Radiographic screening for pulmonary opacities & pleural abnormalities',
    modalities: ['xray'],
    summary: 'Authentic radiograph 00027426_000 analyzed with DenseNet-121 and explainable Grad-CAM heatmap generation.',
    badge: 'NIH ChestX-ray14',
    badgeVariant: 'primary'
  },
  {
    id: 'case_02',
    mrn: 'MIMIC-10002428',
    patient_name: 'PhysioNet MIMIC-IV — Subject 10002428',
    age: 49,
    gender: 'M',
    history: 'De-identified inpatient hospital encounter from Beth Israel Deaconess Medical Center.',
    indication: 'Structured clinical chemistry & hematology observation analysis',
    modalities: ['lab'],
    summary: 'Authentic inpatient laboratory observations extracted from MIMIC-IV Demo v2.2 with automated range checking.',
    badge: 'MIMIC-IV Demo v2.2',
    badgeVariant: 'destructive'
  },
  {
    id: 'case_03',
    mrn: 'PTBXL-06000',
    patient_name: 'PhysioNet PTB-XL — Record 06000',
    age: 64,
    gender: 'M',
    history: 'Clinical 12-lead electrocardiography recording (100 Hz WFDB) from Physikalisch-Technische Bundesanstalt.',
    indication: '12-lead electrophysiology & QRS morphological assessment',
    modalities: ['ecg'],
    summary: 'Authentic 12-lead ECG recording 06000_lr analyzed with 1D Residual CNN and Pan-Tompkins algorithm.',
    badge: 'PTB-XL v1.0.3',
    badgeVariant: 'warning'
  },
  {
    id: 'case_04',
    mrn: 'NIH-00000001',
    patient_name: 'NIH Clinical Center — Patient 00000001',
    age: 58,
    gender: 'M',
    history: 'Authentic de-identified radiograph from NIH Clinical Center with confirmed Cardiomegaly ground truth.',
    indication: 'Cardiomegaly screening & cardiothoracic ratio evaluation',
    modalities: ['xray'],
    summary: 'Authentic radiograph 00000001_000 evaluated for cardiomegaly pathology with Grad-CAM activation.',
    badge: 'NIH ChestX-ray14 (Cardiomegaly)',
    badgeVariant: 'success'
  }
];

export default function SampleCaseLoader({ onLoadCase, isLoadingCase }) {
  const [selectedCaseId, setSelectedCaseId] = useState('case_01');

  const selectedCase = SAMPLE_CASES.find(c => c.id === selectedCaseId) || SAMPLE_CASES[0];

  return (
    <div className="space-y-6">
      {/* Top Banner */}
      <div className="relative overflow-hidden bg-gradient-to-r from-slate-900 via-slate-900 to-slate-950 border border-slate-800 p-6 sm:p-8 rounded-3xl shadow-2xl">
        <div className="space-y-2 max-w-2xl">
          <div className="inline-flex items-center gap-2 px-3 py-1 rounded-full bg-cyan-950/80 border border-cyan-800/80 text-cyan-300 text-xs font-semibold">
            <Sparkles className="w-3.5 h-3.5 text-cyan-400" />
            <span>Pre-Configured Medical Research Cohort</span>
          </div>
          <h2 className="text-2xl font-bold text-white tracking-tight">Clinical Demonstration Cases</h2>
          <p className="text-sm text-slate-400 leading-relaxed">
            Select a verified clinical profile to trigger genuine, CPU-optimized deep learning inference across real radiographs, MRI volumes, ECG rhythm signals, and laboratory PDFs.
          </p>
        </div>
      </div>

      {/* Case Grid */}
      <div className="grid grid-cols-1 md:grid-cols-2 gap-5">
        {SAMPLE_CASES.map((c) => {
          const isSelected = selectedCaseId === c.id;

          return (
            <div
              key={c.id}
              onClick={() => setSelectedCaseId(c.id)}
              className={`p-6 rounded-2xl border transition-all duration-200 cursor-pointer flex flex-col justify-between gap-4 ${
                isSelected
                  ? 'bg-slate-900 border-cyan-500 shadow-xl shadow-cyan-500/10 ring-1 ring-cyan-500/50'
                  : 'bg-slate-900/60 border-slate-800 hover:border-slate-700 hover:bg-slate-900'
              }`}
            >
              <div className="space-y-3">
                <div className="flex items-center justify-between">
                  <Badge variant={c.badgeVariant} className="font-bold">
                    {c.badge}
                  </Badge>
                  <span className="font-mono text-xs text-slate-400">{c.mrn}</span>
                </div>

                <div>
                  <h3 className="text-lg font-bold text-white tracking-tight">{c.patient_name}</h3>
                  <p className="text-xs text-slate-400 mt-0.5">{c.age} years • {c.gender} • {c.history}</p>
                </div>

                <p className="text-xs text-slate-300 leading-relaxed bg-slate-950/70 p-3.5 rounded-xl border border-slate-800/80">
                  {c.summary}
                </p>
              </div>

              <div className="pt-3 border-t border-slate-800 flex items-center justify-between">
                <div className="flex gap-1.5 flex-wrap">
                  {c.modalities.map((m) => (
                    <span
                      key={m}
                      className="px-2 py-0.5 rounded-md uppercase font-mono text-[10px] bg-slate-950 text-slate-300 border border-slate-750"
                    >
                      {m}
                    </span>
                  ))}
                </div>

                <Button
                  size="sm"
                  variant={isSelected ? 'default' : 'secondary'}
                  isLoading={isLoadingCase && isSelected}
                  onClick={(e) => {
                    e.stopPropagation();
                    setSelectedCaseId(c.id);
                    onLoadCase(c);
                  }}
                  className="cursor-pointer font-bold"
                >
                  <Play className="w-3.5 h-3.5 fill-current" />
                  <span>Run Live Case</span>
                </Button>
              </div>
            </div>
          );
        })}
      </div>
    </div>
  );
}

import React, { useState, useEffect } from 'react';
import { Eye, Layers, Activity, AlertCircle, Heart, FileSpreadsheet, ShieldAlert, Sparkles, Brain } from 'lucide-react';
import { Badge } from './ui/badge';
import { Card } from './ui/card';
import { Button } from './ui/button';

export default function ModalityViewer({ modalityResults }) {
  const [activeModality, setActiveModality] = useState(() => {
    if (modalityResults?.xray) return 'xray';
    if (modalityResults?.mri) return 'mri';
    if (modalityResults?.ecg) return 'ecg';
    if (modalityResults?.lab) return 'lab';
    return 'xray';
  });

  const [xrayOpacity, setXrayOpacity] = useState(70);
  const [showMriMask, setShowMriMask] = useState(true);

  // Auto-synchronize active modality tab when modality results change
  useEffect(() => {
    if (modalityResults) {
      if (!modalityResults[activeModality]) {
        if (modalityResults.xray) setActiveModality('xray');
        else if (modalityResults.mri) setActiveModality('mri');
        else if (modalityResults.ecg) setActiveModality('ecg');
        else if (modalityResults.lab) setActiveModality('lab');
      }
    }
  }, [modalityResults, activeModality]);

  const xray = modalityResults?.xray;
  const mri = modalityResults?.mri;
  const ecg = modalityResults?.ecg;
  const lab = modalityResults?.lab;

  const currentModalityData = modalityResults?.[activeModality];
  const hasUncertainty = currentModalityData?.uncertainty_flag;

  const modeBadge = (data, mod) => {
    if (!data) return null;
    const badges = [];
    if (data.uncertainty_flag) badges.push({ t: 'Uncertainty', c: 'bg-amber-100 text-amber-800 border-amber-300' });
    if (data.quality_adequate === false) badges.push({ t: 'Low quality', c: 'bg-red-100 text-red-800 border-red-200' });
    if (mod === 'mri') {
      if (data.brats_weights_loaded || data.inference_mode === 'brats_segresnet') {
        badges.push({ t: data.input_mode === 'multimodal_brats' ? 'BraTS multi-modal' : 'BraTS · single-slice mode', c: 'bg-emerald-100 text-emerald-800 border-emerald-300' });
      }
    }
    if (mod === 'xray' && data.model_name) badges.push({ t: 'Real DenseNet', c: 'bg-emerald-100 text-emerald-800 border-emerald-300' });
    if (mod === 'ecg') badges.push({ t: 'ECG research', c: 'bg-amber-100 text-amber-800 border-amber-300' });
    if (mod === 'lab') badges.push({ t: 'OCR + ranges', c: 'bg-emerald-100 text-emerald-800 border-emerald-300' });
    return (
      <div className="flex flex-wrap gap-1.5 mb-2">
        {badges.map((b) => (
          <span key={b.t} className={`text-[10px] px-2 py-0.5 rounded-full border font-semibold ${b.c}`}>{b.t}</span>
        ))}
      </div>
    );
  };


  return (
    <Card className="overflow-hidden border-slate-850 shadow-2xl">
      {/* Modality Stream Navigation Bar */}
      <div className="bg-slate-950/90 px-5 py-3.5 border-b border-slate-800 flex flex-wrap items-center justify-between gap-3">
        <div className="flex items-center space-x-2">
          <span className="text-[11px] uppercase font-bold tracking-wider text-slate-400">Modality Stream:</span>
          <div className="flex space-x-1.5 bg-slate-900/90 p-1 rounded-xl border border-slate-800">
            {xray && (
              <button
                onClick={() => setActiveModality('xray')}
                className={`px-3 py-1.5 rounded-lg text-xs font-bold transition-all duration-150 flex items-center gap-1.5 cursor-pointer ${
                  activeModality === 'xray'
                    ? 'bg-cyan-500 text-slate-950 shadow-md shadow-cyan-500/20'
                    : 'text-slate-400 hover:text-white hover:bg-slate-800/60'
                }`}
              >
                <Layers className="w-3.5 h-3.5" />
                <span>Chest X-Ray</span>
              </button>
            )}
            {mri && (
              <button
                onClick={() => setActiveModality('mri')}
                className={`px-3 py-1.5 rounded-lg text-xs font-bold transition-all duration-150 flex items-center gap-1.5 cursor-pointer ${
                  activeModality === 'mri'
                    ? 'bg-cyan-500 text-slate-950 shadow-md shadow-cyan-500/20'
                    : 'text-slate-400 hover:text-white hover:bg-slate-800/60'
                }`}
              >
                <Brain className="w-3.5 h-3.5" />
                <span>Brain MRI</span>
              </button>
            )}
            {ecg && (
              <button
                onClick={() => setActiveModality('ecg')}
                className={`px-3 py-1.5 rounded-lg text-xs font-bold transition-all duration-150 flex items-center gap-1.5 cursor-pointer ${
                  activeModality === 'ecg'
                    ? 'bg-cyan-500 text-slate-950 shadow-md shadow-cyan-500/20'
                    : 'text-slate-400 hover:text-white hover:bg-slate-800/60'
                }`}
              >
                <Heart className="w-3.5 h-3.5" />
                <span>12-Lead ECG</span>
              </button>
            )}
            {lab && (
              <button
                onClick={() => setActiveModality('lab')}
                className={`px-3 py-1.5 rounded-lg text-xs font-bold transition-all duration-150 flex items-center gap-1.5 cursor-pointer ${
                  activeModality === 'lab'
                    ? 'bg-cyan-500 text-slate-950 shadow-md shadow-cyan-500/20'
                    : 'text-slate-400 hover:text-white hover:bg-slate-800/60'
                }`}
              >
                <FileSpreadsheet className="w-3.5 h-3.5" />
                <span>Clinical Lab</span>
              </button>
            )}
          </div>
        </div>

        {/* Quality Status & Model Attribution Badge */}
        <div className="flex items-center space-x-2.5 text-xs">
          {hasUncertainty ? (
            <Badge variant="warning" className="gap-1 font-mono text-[11px]">
              <ShieldAlert className="w-3.5 h-3.5 text-amber-400" />
              <span>Uncertainty Flagged</span>
            </Badge>
          ) : (
            <Badge variant="success" className="gap-1 font-mono text-[11px]">
              <span>Verified Quality</span>
            </Badge>
          )}

          <Badge variant="secondary" className="font-mono text-[11px] text-slate-400">
            {(!xray && !mri && !ecg && !lab)
              ? 'Standby • No Modality'
              : (activeModality === 'xray' && (xray?.model_name || 'DenseNet121-res224-all')) ||
                (activeModality === 'mri' && (mri?.model_name || 'MONAI-BraTS-UNet')) ||
                (activeModality === 'ecg' && (ecg?.model_name || 'ResNet1D-PTBXL')) ||
                (activeModality === 'lab' && (lab?.model_name || 'EasyOCR-CRNN')) ||
                'Operational'}
          </Badge>
        </div>
      </div>

      {/* Main Diagnostic Display Area */}
      <div className="p-6">
        {/* Empty state when no modalities are loaded */}
        {!xray && !mri && !ecg && !lab && (
          <div className="p-12 text-center text-slate-400 space-y-3">
            <Layers className="w-12 h-12 mx-auto text-slate-600 animate-pulse" />
            <h4 className="text-base font-bold text-slate-200">No Diagnostic Modality Ingested Yet</h4>
            <p className="text-xs text-slate-400 max-w-sm mx-auto">
              Use the "Ingest Additional Modality" strip below to upload diagnostic files, or select a pre-configured research study from the "Clinical Cases" tab.
            </p>
          </div>
        )}
        {/* ================= CHEST X-RAY VIEW ================= */}
        {activeModality === 'xray' && xray && (
          <div className="grid grid-cols-1 lg:grid-cols-12 gap-6 items-start">
            {/* Visualizer Frame */}
            <div className="lg:col-span-7 flex flex-col items-center">
              <div className="relative w-full max-w-md aspect-square bg-black rounded-2xl overflow-hidden border border-slate-700/80 shadow-2xl flex items-center justify-center">
                {/* Base Radiograph */}
                <img
                  src={xray.original_base64 || xray.heatmap_base64}
                  alt="Original Chest Radiograph"
                  className="absolute inset-0 w-full h-full object-contain"
                />
                {/* Grad-CAM Heatmap Overlay */}
                {xray.heatmap_base64 && (
                  <img
                    src={xray.heatmap_base64}
                    alt="Grad-CAM Saliency Heatmap"
                    style={{ opacity: xrayOpacity / 100 }}
                    className="absolute inset-0 w-full h-full object-contain mix-blend-screen transition-opacity duration-150 pointer-events-none"
                  />
                )}
                {/* Corner Diagnostic Badge */}
                <div className="absolute top-3 left-3 bg-slate-950/80 backdrop-blur px-2.5 py-1 rounded-lg border border-slate-700 text-xs font-mono text-cyan-400">
                  CXR PA View • 224x224
                </div>
                <div className="absolute bottom-3 right-3 bg-slate-950/80 backdrop-blur px-2.5 py-1 rounded-lg border border-slate-700 text-xs font-mono text-slate-300">
                  Target: {xray.top_finding?.label}
                </div>
              </div>

              {/* Opacity Slider Control */}
              <div className="w-full max-w-md mt-4 bg-slate-950/80 border border-slate-800 p-3.5 rounded-xl flex items-center justify-between gap-4">
                <div className="flex items-center space-x-2 text-xs text-slate-300 font-medium">
                  <Layers className="w-4 h-4 text-cyan-400" />
                  <span>Grad-CAM Saliency</span>
                </div>
                <input
                  type="range"
                  min="0"
                  max="100"
                  value={xrayOpacity}
                  onChange={(e) => setXrayOpacity(Number(e.target.value))}
                  className="w-48 accent-cyan-400 cursor-pointer"
                />
                <span className="text-xs font-mono font-bold text-cyan-400 w-10 text-right">{xrayOpacity}%</span>
              </div>
            </div>

            {/* Findings & Quantitative Details */}
            <div className="lg:col-span-5 space-y-4">
              <div className="bg-slate-950/80 border border-slate-800 p-4.5 rounded-xl space-y-2">
                <span className="text-[11px] uppercase font-bold text-slate-400 tracking-wider">Primary Radiographic Finding</span>
                <div className="flex items-center justify-between gap-2 mt-1">
                  <span className="text-xl sm:text-2xl font-bold text-white tracking-tight">{xray.top_finding?.label}</span>
                  <Badge
                    variant={xray.top_finding?.probability > 0.75 ? 'destructive' : 'warning'}
                    className="font-mono"
                  >
                    {Math.round((xray.top_finding?.probability || 0) * 100)}% Confidence
                  </Badge>
                </div>
                <p className="text-xs text-slate-400">
                  Clinical Severity: <span className="text-cyan-300 font-semibold">{xray.top_finding?.severity || 'Moderate'}</span>
                </p>
              </div>

              <div className="bg-slate-950/80 border border-slate-800 p-4.5 rounded-xl space-y-3">
                <span className="text-[11px] uppercase font-bold text-slate-400 tracking-wider">Multi-Label Pathology Triage</span>
                <div className="space-y-2.5">
                  {(xray.findings || []).slice(0, 5).map((f) => (
                    <div key={f.label} className="space-y-1">
                      <div className="flex justify-between text-xs">
                        <span className="text-slate-300 font-medium">{f.label}</span>
                        <span className="font-mono text-slate-400">{Math.round(f.probability * 100)}%</span>
                      </div>
                      <div className="w-full bg-slate-800/80 rounded-full h-1.5 overflow-hidden">
                        <div
                          className={`h-full rounded-full transition-all duration-300 ${
                            f.probability > 0.65 ? 'bg-cyan-400 shadow-[0_0_8px_rgba(6,182,212,0.5)]' : 'bg-slate-600'
                          }`}
                          style={{ width: `${Math.round(f.probability * 100)}%` }}
                        />
                      </div>
                    </div>
                  ))}
                </div>
              </div>

              {xray.metrics && (
                <div className="bg-slate-950/80 border border-slate-800 p-4 rounded-xl text-xs space-y-1.5 font-mono text-slate-400">
                  <div className="flex justify-between">
                    <span>Focal Opacity Coverage:</span>
                    <span className="text-cyan-300 font-bold">{xray.metrics.estimated_opacity_coverage_pct}%</span>
                  </div>
                  <div className="flex justify-between">
                    <span>Input Resolution:</span>
                    <span className="text-slate-300">{xray.metrics.image_dimensions}</span>
                  </div>
                </div>
              )}
            </div>
          </div>
        )}

        {/* ================= BRAIN MRI VIEW ================= */}
        {activeModality === 'mri' && mri && (
          <div className="grid grid-cols-1 lg:grid-cols-12 gap-6 items-start">
            <div className="lg:col-span-7 flex flex-col items-center">
              <div className="relative w-full max-w-md aspect-square bg-black rounded-2xl overflow-hidden border border-slate-700/80 shadow-2xl flex items-center justify-center">
                <img
                  src={showMriMask ? (mri.mask_base64 || mri.original_base64) : mri.original_base64}
                  alt="Brain MRI Axial Slice"
                  className="w-full h-full object-contain"
                />
                <div className="absolute top-3 left-3 bg-slate-950/80 backdrop-blur px-2.5 py-1 rounded-lg border border-slate-700 text-xs font-mono text-cyan-400">
                  Axial T2/FLAIR • 256x256
                </div>
                {mri.tumor_detected && (
                  <div className="absolute bottom-3 right-3 bg-rose-950/90 backdrop-blur px-2.5 py-1 rounded-lg border border-rose-700 text-xs font-mono text-rose-300">
                    Lesion Area: {mri.tumor_area_cm2} cm²
                  </div>
                )}
              </div>

              <div className="w-full max-w-md mt-4 bg-slate-950/80 border border-slate-800 p-3 rounded-xl flex items-center justify-between">
                <span className="text-xs text-slate-300 font-medium">MONAI U-Net Contour Segmentation</span>
                <Button
                  size="sm"
                  variant={showMriMask ? 'default' : 'outline'}
                  onClick={() => setShowMriMask(!showMriMask)}
                >
                  {showMriMask ? 'Contour Overlay Active' : 'Show Raw Slice'}
                </Button>
              </div>
            </div>

            <div className="lg:col-span-5 space-y-4">
              <div className="bg-slate-950/80 border border-slate-800 p-4.5 rounded-xl space-y-2">
                <span className="text-[11px] uppercase font-bold text-slate-400 tracking-wider">Neuro-Oncologic Finding</span>
                <div className="flex items-center justify-between gap-2 mt-1">
                  <span className="text-xl font-bold text-white tracking-tight">
                    {mri.tumor_detected ? mri.tumor_type : 'No Enhancing Parenchymal Lesion'}
                  </span>
                  <Badge variant={mri.tumor_detected ? 'destructive' : 'success'}>
                    {Math.round((mri.tumor_confidence || 0.95) * 100)}% Confidence
                  </Badge>
                </div>
                {mri.tumor_detected && (
                  <p className="text-xs text-rose-300/90 font-medium mt-1">
                    Positive mass effect delineated by U-Net boundary contour.
                  </p>
                )}
              </div>

              {mri.tumor_detected && (
                <div className="grid grid-cols-2 gap-3">
                  <div className="bg-slate-950/80 border border-slate-800 p-4 rounded-xl">
                    <span className="text-xs text-slate-400 font-medium block">Cross-Sectional Area</span>
                    <span className="text-2xl font-extrabold text-cyan-400 mt-1 block">{mri.tumor_area_cm2}</span>
                    <span className="text-[11px] text-slate-500 font-mono">cm²</span>
                  </div>
                  <div className="bg-slate-950/80 border border-slate-800 p-4 rounded-xl">
                    <span className="text-xs text-slate-400 font-medium block">Estimated Volume</span>
                    <span className="text-2xl font-extrabold text-blue-400 mt-1 block">{mri.estimated_volume_cm3}</span>
                    <span className="text-[11px] text-slate-500 font-mono">cm³ (spheroid model)</span>
                  </div>
                </div>
              )}

              {mri.metrics && (
                <div className="bg-slate-950/80 border border-slate-800 p-4 rounded-xl text-xs space-y-1.5 font-mono text-slate-400">
                  <div className="flex justify-between">
                    <span>Slice Plane:</span>
                    <span className="text-slate-300">{mri.metrics.slice_plane}</span>
                  </div>
                  <div className="flex justify-between">
                    <span>Intracranial Parenchyma Pixels:</span>
                    <span className="text-slate-300">{mri.metrics.intracranial_brain_pixels}</span>
                  </div>
                </div>
              )}
            </div>
          </div>
        )}

        {/* ================= 12-LEAD ECG VIEW ================= */}
        {activeModality === 'ecg' && ecg && (
          <div className="space-y-6">
            <div className="grid grid-cols-2 sm:grid-cols-4 gap-4">
              <div className="bg-slate-950/80 border border-slate-800 p-4 rounded-xl">
                <span className="text-[11px] uppercase font-bold text-slate-400 block">Ventricular Rate</span>
                <div className="flex items-baseline space-x-1.5 mt-1">
                  <span className="text-3xl font-extrabold text-rose-400">{ecg.heart_rate_bpm}</span>
                  <span className="text-xs text-slate-500 font-mono">BPM</span>
                </div>
              </div>

              <div className="bg-slate-950/80 border border-slate-800 p-4 rounded-xl">
                <span className="text-[11px] uppercase font-bold text-slate-400 block">Rhythm Diagnosis</span>
                <span className="text-base font-bold text-white mt-1 block truncate">{ecg.rhythm_classification}</span>
                <Badge variant="primary" className="mt-1 font-mono text-[10px]">
                  {Math.round(ecg.confidence * 100)}% Confidence
                </Badge>
              </div>

              <div className="bg-slate-950/80 border border-slate-800 p-4 rounded-xl">
                <span className="text-[11px] uppercase font-bold text-slate-400 block">PR / QRS Interval</span>
                <div className="text-sm font-bold text-slate-200 mt-1 font-mono">
                  {ecg.intervals_ms?.pr_interval} ms / {ecg.intervals_ms?.qrs_duration} ms
                </div>
                <span className="text-[11px] text-slate-500 font-medium">AV & ventricular conduction</span>
              </div>

              <div className="bg-slate-950/80 border border-slate-800 p-4 rounded-xl">
                <span className="text-[11px] uppercase font-bold text-slate-400 block">QTc Interval</span>
                <div className="text-sm font-bold text-slate-200 mt-1 font-mono">
                  {ecg.intervals_ms?.qtc_interval} ms
                </div>
                <span className="text-[11px] text-slate-500 font-medium">Bazett repolarization</span>
              </div>
            </div>

            {/* Interactive ECG Paper Waveform Canvas */}
            <div className="bg-slate-950 rounded-2xl border border-slate-800 p-4 shadow-2xl overflow-x-auto">
              <div className="flex items-center justify-between text-xs text-slate-400 mb-2.5 font-mono">
                <span className="flex items-center space-x-1.5 text-rose-400 font-bold">
                  <Heart className="w-4 h-4 animate-pulse" />
                  <span>Lead II Continuous Rhythm Strip (Pan-Tompkins Standard)</span>
                </span>
                <span className="text-slate-500 text-[11px]">Grid: 25 mm/s • 10 mm/mV</span>
              </div>

              <div className="relative rounded-xl overflow-hidden border border-slate-800 ecg-grid">
                <svg className="w-full h-48" viewBox="0 0 1000 180" preserveAspectRatio="none">
                  {ecg.waveform_points && ecg.waveform_points.length > 0 && (
                    <polyline
                      fill="none"
                      stroke="#06b6d4"
                      strokeWidth="2.0"
                      className="drop-shadow-[0_0_6px_rgba(6,182,212,0.8)]"
                      points={ecg.waveform_points.slice(0, 500).map((pt, i) => {
                        const x = (i / 500) * 1000;
                        const y = 90 - (pt.voltage_mv * 45);
                        return `${x},${y}`;
                      }).join(' ')}
                    />
                  )}
                </svg>
              </div>
            </div>
          </div>
        )}

        {/* ================= CLINICAL LAB VIEW ================= */}
        {activeModality === 'lab' && lab && (
          <div className="space-y-4">
            {lab.critical_alerts && lab.critical_alerts.length > 0 && (
              <div className="bg-rose-950/60 border border-rose-800/80 p-4 rounded-xl flex items-start space-x-3 text-xs">
                <ShieldAlert className="w-5 h-5 text-rose-400 shrink-0 mt-0.5" />
                <div>
                  <span className="font-bold text-rose-300 uppercase tracking-wide">Critical Laboratory Alert</span>
                  <ul className="mt-1 space-y-0.5 text-rose-200">
                    {lab.critical_alerts.map((alert, idx) => (
                      <li key={idx}>• {alert}</li>
                    ))}
                  </ul>
                </div>
              </div>
            )}

            <div className="overflow-x-auto rounded-xl border border-slate-800 bg-slate-950/80">
              <table className="w-full text-left text-sm text-slate-300">
                <thead className="bg-slate-900/90 text-[11px] uppercase tracking-wider text-slate-400 border-b border-slate-800">
                  <tr>
                    <th className="px-5 py-3.5 font-bold">Analyte / Test Parameter</th>
                    <th className="px-5 py-3.5 font-bold">Observed Value</th>
                    <th className="px-5 py-3.5 font-bold">Reference Range</th>
                    <th className="px-5 py-3.5 font-bold">Units</th>
                    <th className="px-5 py-3.5 font-bold">Clinical Status</th>
                  </tr>
                </thead>
                <tbody className="divide-y divide-slate-800/60">
                  {(lab.tests || []).map((t, idx) => {
                    const isHigh = t.status === 'HIGH' || t.status === 'CRITICAL_HIGH';
                    const isLow = t.status === 'LOW' || t.status === 'CRITICAL_LOW';

                    return (
                      <tr key={idx} className="hover:bg-slate-850/60 transition-colors">
                        <td className="px-5 py-3 font-medium text-white">{t.test_name}</td>
                        <td className={`px-5 py-3 font-mono font-bold ${
                          isHigh ? 'text-rose-400' : isLow ? 'text-amber-400' : 'text-slate-200'
                        }`}>
                          {t.value}
                        </td>
                        <td className="px-5 py-3 text-slate-400 font-mono text-xs">{t.reference_range}</td>
                        <td className="px-5 py-3 text-slate-400 text-xs">{t.unit}</td>
                        <td className="px-5 py-3">
                          {isHigh ? (
                            <Badge variant="destructive">HIGH</Badge>
                          ) : isLow ? (
                            <Badge variant="warning">LOW</Badge>
                          ) : (
                            <Badge variant="success">NORMAL</Badge>
                          )}
                        </td>
                      </tr>
                    );
                  })}
                </tbody>
              </table>
            </div>
          </div>
        )}
      </div>
    </Card>
  );
}

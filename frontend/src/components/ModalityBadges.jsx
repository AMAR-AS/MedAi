import React from "react";
import { Badge } from "./ui/badge";

const STATUS_STYLE = {
  real_pretrained: "bg-emerald-100 text-emerald-800 border-emerald-300",
  brats_weights_loaded: "bg-emerald-100 text-emerald-800 border-emerald-300",
  real_ocr: "bg-emerald-100 text-emerald-800 border-emerald-300",
  checkpoint_present_unverified: "bg-amber-100 text-amber-800 border-amber-300",
  weights_missing: "bg-red-100 text-red-800 border-red-300",
  template: "bg-slate-100 text-slate-700 border-slate-300",
};

const LABELS = {
  chest_xray: "CXR",
  brain_mri: "MRI",
  ecg: "ECG",
  laboratory: "Lab",
};

export default function ModalityBadges({ health }) {
  if (!health?.modalities) {
    return (
      <div className="flex flex-wrap gap-2">
        <Badge className="bg-slate-100 text-slate-600">Models: loading…</Badge>
      </div>
    );
  }
  return (
    <div className="flex flex-wrap gap-2 items-center">
      {Object.entries(health.modalities).map(([key, info]) => {
        const st = info?.status || "unknown";
        const cls = STATUS_STYLE[st] || "bg-slate-100 text-slate-700";
        const note =
          key === "brain_mri"
            ? "BraTS weights · single-slice mode"
            : key === "ecg"
            ? "Checkpoint · verify metrics"
            : info?.engine || st;
        return (
          <Badge key={key} className={`${cls} border`} title={note}>
            {LABELS[key] || key}: {st.replace(/_/g, " ")}
          </Badge>
        );
      })}
      {health.llm_path && (
        <Badge className="bg-slate-100 text-slate-700 border border-slate-300" title="Report generator">
          LLM: {health.llm_path}
        </Badge>
      )}
      <Badge className="bg-rose-50 text-rose-700 border border-rose-200">Research only</Badge>
    </div>
  );
}

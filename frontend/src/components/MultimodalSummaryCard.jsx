import React from 'react';
import { GitMerge, AlertCircle, AlertTriangle, CheckCircle, ShieldCheck, Sparkles } from 'lucide-react';
import { Card } from './ui/card';
import { Badge } from './ui/badge';

export default function MultimodalSummaryCard({ multimodalSummary }) {
  if (!multimodalSummary) return null;

  const correlations = multimodalSummary.correlations || [];
  const discordances = multimodalSummary.discordances || [];
  const risk = multimodalSummary.risk_level || 'Moderate';

  const getRiskVariant = (r) => {
    switch (String(r || '').toLowerCase()) {
      case 'high':
      case 'critical':
        return 'destructive';
      case 'moderate':
        return 'warning';
      default:
        return 'success';
    }
  };

  return (
    <Card className="overflow-hidden border-slate-850 shadow-xl space-y-5 p-6">
      {/* Header with Risk Tiers */}
      <div className="flex flex-col sm:flex-row sm:items-center justify-between gap-3 border-b border-slate-800 pb-4">
        <div className="flex items-center space-x-3">
          <div className="w-9 h-9 rounded-xl bg-cyan-950/80 border border-cyan-800/80 flex items-center justify-center">
            <GitMerge className="w-4 h-4 text-cyan-400" />
          </div>
          <div>
            <h3 className="text-base font-bold text-white tracking-tight flex items-center gap-2">
              <span>Multimodal Clinical Intelligence</span>
              <Sparkles className="w-3.5 h-3.5 text-cyan-400" />
            </h3>
            <p className="text-xs text-slate-400">Cross-modality evidence synthesis & discordance triage</p>
          </div>
        </div>

        <div className="flex items-center space-x-2 self-start sm:self-auto">
          <span className="text-[11px] text-slate-400 uppercase font-bold tracking-wider">Triage Tier:</span>
          <Badge variant={getRiskVariant(risk)} className="text-xs font-mono font-bold">
            {risk} Risk
          </Badge>
        </div>
      </div>

      {/* Correlated Clinical Insights */}
      {correlations.length > 0 && (
        <div className="space-y-3">
          <span className="text-[11px] uppercase font-bold text-slate-400 tracking-wider block">
            Evidence-Correlated Clinical Insights ({correlations.length})
          </span>
          <div className="space-y-2.5">
            {correlations.map((c, idx) => (
              <div
                key={idx}
                className="bg-slate-950/80 border border-slate-800/80 p-4 rounded-xl text-xs space-y-2 hover:border-slate-700/80 transition-colors"
              >
                <div className="flex items-center justify-between">
                  <span className="font-bold text-cyan-300 text-sm tracking-tight">{c.category || 'Diagnostic Correlation'}</span>
                  <div className="flex items-center gap-1.5 flex-wrap">
                    {(c.modalities || []).map((m) => (
                      <span
                        key={m}
                        className="px-2 py-0.5 rounded-md uppercase font-mono text-[10px] bg-slate-900 text-slate-300 border border-slate-750"
                      >
                        {m}
                      </span>
                    ))}
                  </div>
                </div>
                <p className="text-slate-300 leading-relaxed font-sans">{c.observation}</p>
              </div>
            ))}
          </div>
        </div>
      )}

      {/* Clinical Discordances */}
      {discordances.length > 0 && (
        <div className="space-y-3">
          <span className="text-[11px] uppercase font-bold text-amber-400 tracking-wider flex items-center space-x-1.5">
            <AlertTriangle className="w-4 h-4 text-amber-400" />
            <span>Clinical Discordance / Second-Opinion Alerts ({discordances.length})</span>
          </span>
          <div className="space-y-2.5">
            {discordances.map((d, idx) => (
              <div
                key={idx}
                className="bg-amber-950/20 border border-amber-900/50 p-4 rounded-xl text-xs space-y-2"
              >
                <span className="font-bold text-amber-300 text-sm block">{d.category}</span>
                <p className="text-slate-300 leading-relaxed">{d.description}</p>
                <div className="bg-amber-950/60 p-2.5 rounded-lg border border-amber-800/60 text-amber-200 mt-1">
                  <span className="font-bold">Recommended Clinical Action: </span>
                  {d.action_recommended}
                </div>
              </div>
            ))}
          </div>
        </div>
      )}

      {/* Grounding Disclaimer */}
      <div className="flex items-center space-x-2 text-[11px] text-slate-400 pt-2 border-t border-slate-800/60 font-medium">
        <ShieldCheck className="w-3.5 h-3.5 text-cyan-400 shrink-0" />
        <span>Algorithmic cross-modal synthesis requires validation by a board-certified specialist.</span>
      </div>
    </Card>
  );
}

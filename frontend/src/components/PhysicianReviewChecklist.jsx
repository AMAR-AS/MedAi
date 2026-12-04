import React, { useEffect, useState } from "react";
import axios from "axios";
import { Button } from "./ui/button";
import { Card } from "./ui/card";

export default function PhysicianReviewChecklist({ examinationId, reportId, onComplete }) {
  const [items, setItems] = useState([]);
  const [checked, setChecked] = useState({});
  const [notes, setNotes] = useState("");
  const [msg, setMsg] = useState("");
  const [minRequired, setMinRequired] = useState([]);

  useEffect(() => {
    axios.get("/api/review-protocol/checklist").then((r) => {
      setItems(r.data.items || []);
      setMinRequired(r.data.min_required || []);
    }).catch(() => {});
  }, []);

  const toggle = (id) => setChecked((c) => ({ ...c, [id]: !c[id] }));

  const submit = async (recommendation) => {
    const checked_ids = Object.keys(checked).filter((k) => checked[k]);
    try {
      const res = await axios.post("/api/review-protocol/complete", {
        examination_id: examinationId,
        report_id: reportId,
        checked_ids,
        notes,
        recommendation,
      });
      setMsg(res.data.message);
      if (res.data.complete) onComplete?.(res.data);
    } catch (e) {
      setMsg(e?.response?.data?.detail || e.message);
    }
  };

  if (!examinationId) return null;

  return (
    <Card className="p-4 space-y-3 border-slate-800">
      <h3 className="text-sm font-semibold text-slate-200">Physician Review Protocol</h3>
      <ul className="space-y-2">
        {items.map((it) => (
          <li key={it.id} className="flex items-start gap-2 text-xs text-slate-300">
            <input type="checkbox" checked={!!checked[it.id]} onChange={() => toggle(it.id)} className="mt-0.5" />
            <span>
              {it.label}
              {minRequired.includes(it.id) && <span className="text-amber-400"> *</span>}
            </span>
          </li>
        ))}
      </ul>
      <textarea
        className="w-full text-xs bg-slate-900 border border-slate-700 rounded-lg p-2 text-slate-200"
        rows={2}
        placeholder="Review notes"
        value={notes}
        onChange={(e) => setNotes(e.target.value)}
      />
      <div className="flex gap-2">
        <Button size="sm" onClick={() => submit("approve")}>Record review</Button>
        <Button size="sm" variant="outline" onClick={() => submit("revise")}>Needs revision</Button>
      </div>
      {msg && <p className="text-xs text-slate-400">{msg}</p>}
    </Card>
  );
}

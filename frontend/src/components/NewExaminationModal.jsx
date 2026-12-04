import React, { useState } from 'react';
import { Upload, Plus, Check, Layers, Brain, Heart, FileSpreadsheet } from 'lucide-react';
import axios from 'axios';
import { Button } from './ui/button';
import { Badge } from './ui/badge';
import { Dialog, DialogContent, DialogHeader, DialogTitle, DialogDescription } from './ui/dialog';

export default function NewExaminationModal({ isOpen, onClose, onExamCreated, patients }) {
  const [patientMode, setPatientMode] = useState('existing'); // 'existing' or 'new'
  const [selectedPatientId, setSelectedPatientId] = useState(patients[0]?.id || '');
  const [mrn, setMrn] = useState(`MRN-${Date.now().toString().slice(-6)}`);
  const [fullName, setFullName] = useState('');
  const [age, setAge] = useState(55);
  const [gender, setGender] = useState('M');
  const [medicalHistory, setMedicalHistory] = useState('');
  const [clinicalIndication, setClinicalIndication] = useState('Acute chest discomfort and shortness of breath');
  const [selectedModalities, setSelectedModalities] = useState(['xray', 'ecg', 'lab']);
  const [isSubmitting, setIsSubmitting] = useState(false);

  const toggleModality = (mod) => {
    if (selectedModalities.includes(mod)) {
      setSelectedModalities(selectedModalities.filter(m => m !== mod));
    } else {
      setSelectedModalities([...selectedModalities, mod]);
    }
  };

  const handleSubmit = async (e) => {
    e.preventDefault();
    setIsSubmitting(true);

    try {
      let patientId = selectedPatientId;

      if (patientMode === 'new') {
        const pRes = await axios.post('/api/patients/', {
          mrn,
          full_name: fullName || 'Anonymous Patient',
          age: Number(age),
          gender,
          medical_history: medicalHistory
        });
        patientId = pRes.data.id;
      }

      const examRes = await axios.post('/api/examinations/', {
        patient_id: patientId,
        modality_types: selectedModalities,
        clinical_indication: clinicalIndication,
        notes: 'Created via MedReport AI workstation'
      });

      onExamCreated(examRes.data);
      onClose();
    } catch (err) {
      alert('Error creating examination: ' + (err.response?.data?.detail || err.message));
    } finally {
      setIsSubmitting(false);
    }
  };

  return (
    <Dialog open={isOpen} onOpenChange={(open) => !open && onClose()}>
      <DialogContent onClose={onClose}>
        <DialogHeader>
          <DialogTitle>Create Clinical Examination</DialogTitle>
          <DialogDescription>
            Register or select a patient to initialize a synchronized multimodal diagnostic session.
          </DialogDescription>
        </DialogHeader>

        <form onSubmit={handleSubmit} className="p-6 space-y-5">
          {/* Patient Selection Tabs */}
          <div>
            <label className="block text-[11px] font-bold text-slate-400 uppercase tracking-wider mb-2">
              Patient Record
            </label>
            <div className="grid grid-cols-2 gap-2 bg-slate-950/80 p-1 rounded-xl border border-slate-800">
              <button
                type="button"
                onClick={() => setPatientMode('existing')}
                className={`py-2 text-xs font-bold rounded-lg transition cursor-pointer ${
                  patientMode === 'existing'
                    ? 'bg-cyan-500 text-slate-950 shadow-md shadow-cyan-500/20'
                    : 'text-slate-400 hover:text-white hover:bg-slate-850'
                }`}
              >
                Existing Patient ({patients.length})
              </button>
              <button
                type="button"
                onClick={() => setPatientMode('new')}
                className={`py-2 text-xs font-bold rounded-lg transition cursor-pointer ${
                  patientMode === 'new'
                    ? 'bg-cyan-500 text-slate-950 shadow-md shadow-cyan-500/20'
                    : 'text-slate-400 hover:text-white hover:bg-slate-850'
                }`}
              >
                + Register New Patient
              </button>
            </div>
          </div>

          {/* Form Fields: Existing Patient Dropdown */}
          {patientMode === 'existing' && (
            <div>
              <label className="block text-xs font-medium text-slate-300 mb-1.5">Select Patient</label>
              <select
                value={selectedPatientId}
                onChange={(e) => setSelectedPatientId(e.target.value)}
                className="w-full bg-slate-950 border border-slate-800 rounded-xl px-3.5 py-2.5 text-xs text-white focus:border-cyan-400 focus:outline-none transition cursor-pointer"
              >
                {patients.map((p) => (
                  <option key={p.id} value={p.id}>
                    {p.full_name} ({p.mrn}) • {p.age}y / {p.gender}
                  </option>
                ))}
              </select>
            </div>
          )}

          {/* Form Fields: New Patient Registration */}
          {patientMode === 'new' && (
            <div className="space-y-3.5 bg-slate-950/60 p-4 rounded-2xl border border-slate-800/80">
              <div className="grid grid-cols-2 gap-3">
                <div>
                  <label className="block text-[11px] text-slate-400 font-medium mb-1">Full Legal Name</label>
                  <input
                    type="text"
                    required
                    placeholder="e.g. Johnathan Doe"
                    value={fullName}
                    onChange={(e) => setFullName(e.target.value)}
                    className="w-full bg-slate-900 border border-slate-750 rounded-xl px-3 py-2 text-xs text-white focus:border-cyan-400 focus:outline-none transition"
                  />
                </div>
                <div>
                  <label className="block text-[11px] text-slate-400 font-medium mb-1">Medical Record Number (MRN)</label>
                  <input
                    type="text"
                    required
                    value={mrn}
                    onChange={(e) => setMrn(e.target.value)}
                    className="w-full bg-slate-900 border border-slate-750 rounded-xl px-3 py-2 text-xs font-mono text-cyan-300 focus:border-cyan-400 focus:outline-none transition"
                  />
                </div>
              </div>

              <div className="grid grid-cols-2 gap-3">
                <div>
                  <label className="block text-[11px] text-slate-400 font-medium mb-1">Age</label>
                  <input
                    type="number"
                    min="1"
                    max="120"
                    value={age}
                    onChange={(e) => setAge(e.target.value)}
                    className="w-full bg-slate-900 border border-slate-750 rounded-xl px-3 py-2 text-xs text-white focus:border-cyan-400 focus:outline-none transition"
                  />
                </div>
                <div>
                  <label className="block text-[11px] text-slate-400 font-medium mb-1">Biological Sex</label>
                  <select
                    value={gender}
                    onChange={(e) => setGender(e.target.value)}
                    className="w-full bg-slate-900 border border-slate-750 rounded-xl px-3 py-2 text-xs text-white focus:border-cyan-400 focus:outline-none transition cursor-pointer"
                  >
                    <option value="M">Male</option>
                    <option value="F">Female</option>
                    <option value="Other">Other / Non-Binary</option>
                  </select>
                </div>
              </div>

              <div>
                <label className="block text-[11px] text-slate-400 font-medium mb-1">Past Medical History</label>
                <input
                  type="text"
                  placeholder="e.g. Type 2 Diabetes, Hypertension, Smoker"
                  value={medicalHistory}
                  onChange={(e) => setMedicalHistory(e.target.value)}
                  className="w-full bg-slate-900 border border-slate-750 rounded-xl px-3 py-2 text-xs text-white focus:border-cyan-400 focus:outline-none transition"
                />
              </div>
            </div>
          )}

          {/* Clinical Indication */}
          <div>
            <label className="block text-xs font-medium text-slate-300 mb-1.5">Clinical Indication / Reason for Exam</label>
            <input
              type="text"
              required
              value={clinicalIndication}
              onChange={(e) => setClinicalIndication(e.target.value)}
              placeholder="e.g. Progressive dyspnea and productive cough for 4 days"
              className="w-full bg-slate-950 border border-slate-800 rounded-xl px-3.5 py-2.5 text-xs text-white focus:border-cyan-400 focus:outline-none transition"
            />
          </div>

          {/* Modality Selectors */}
          <div>
            <label className="block text-[11px] font-bold text-slate-400 uppercase tracking-wider mb-2">
              Planned Diagnostic Modalities
            </label>
            <div className="grid grid-cols-2 sm:grid-cols-4 gap-2.5">
              {[
                { id: 'xray', label: 'Chest X-Ray', icon: Layers },
                { id: 'mri', label: 'Brain MRI', icon: Brain },
                { id: 'ecg', label: '12-Lead ECG', icon: Heart },
                { id: 'lab', label: 'Clinical Lab', icon: FileSpreadsheet },
              ].map(({ id, label, icon: Icon }) => {
                const isSelected = selectedModalities.includes(id);

                return (
                  <button
                    key={id}
                    type="button"
                    onClick={() => toggleModality(id)}
                    className={`p-3 rounded-xl border flex flex-col items-center justify-center gap-1.5 transition-all cursor-pointer ${
                      isSelected
                        ? 'bg-cyan-950/80 border-cyan-500 text-cyan-300 shadow-md shadow-cyan-500/10'
                        : 'bg-slate-950 text-slate-400 border-slate-800 hover:border-slate-700 hover:text-slate-200'
                    }`}
                  >
                    <Icon className="w-4 h-4" />
                    <span className="text-xs font-bold">{label}</span>
                  </button>
                );
              })}
            </div>
          </div>

          <div className="pt-4 border-t border-slate-800 flex items-center justify-end space-x-3">
            <Button
              type="button"
              variant="ghost"
              onClick={onClose}
            >
              Cancel
            </Button>
            <Button
              type="submit"
              variant="default"
              isLoading={isSubmitting}
            >
              <Plus className="w-4 h-4" />
              <span>Initialize Examination</span>
            </Button>
          </div>
        </form>
      </DialogContent>
    </Dialog>
  );
}

import React, { useState, useEffect } from 'react';
import axios from 'axios';
import { 
  Database, ShieldCheck, CheckCircle2, AlertCircle, AlertTriangle, 
  RefreshCw, ExternalLink, FileCheck, HardDrive, Hash, Lock, 
  Info, Activity, Eye, Layers, ChevronRight, X
} from 'lucide-react';
import { Card } from './ui/card';
import { Badge } from './ui/badge';
import { Button } from './ui/button';

export default function DatasetManagement() {
  const [datasets, setDatasets] = useState([]);
  const [loading, setLoading] = useState(true);
  const [error, setError] = useState(null);
  const [verifyingId, setVerifyingId] = useState(null);
  const [selectedDataset, setSelectedDataset] = useState(null);
  const [detailModalOpen, setDetailModalOpen] = useState(false);
  const [modalLoading, setModalLoading] = useState(false);
  const [detailData, setDetailData] = useState(null);

  const fetchDatasets = async () => {
    setLoading(true);
    setError(null);
    try {
      const res = await axios.get('/api/v1/datasets');
      setDatasets(res.data);
    } catch (err) {
      console.error('Failed to load datasets:', err);
      setError(err.response?.data?.detail || err.message || 'Failed to fetch datasets');
    } finally {
      setLoading(false);
    }
  };

  useEffect(() => {
    fetchDatasets();
  }, []);

  const handleVerify = async (datasetId) => {
    setVerifyingId(datasetId);
    try {
      const res = await axios.post(`/api/v1/datasets/${datasetId}/verify`);
      // Update local dataset status
      setDatasets(prev => prev.map(d => {
        if (d.dataset_id === datasetId) {
          return {
            ...d,
            verification_status: res.data.status,
            last_verified_at: res.data.verified_at
          };
        }
        return d;
      }));
      // If modal is open for this dataset, reload details
      if (selectedDataset && selectedDataset.dataset_id === datasetId) {
        handleViewDetails({ ...selectedDataset, verification_status: res.data.status });
      }
    } catch (err) {
      alert(`Verification failed for ${datasetId}: ` + (err.response?.data?.detail || err.message));
    } finally {
      setVerifyingId(null);
    }
  };

  const handleViewDetails = async (dataset) => {
    setSelectedDataset(dataset);
    setDetailModalOpen(true);
    setModalLoading(true);
    try {
      const res = await axios.get(`/api/v1/datasets/${dataset.dataset_id}`);
      setDetailData(res.data);
    } catch (err) {
      console.error('Failed to get dataset details:', err);
      setDetailData(dataset);
    } finally {
      setModalLoading(false);
    }
  };

  const getStatusBadge = (status) => {
    switch (status) {
      case 'VERIFIED':
        return (
          <span className="inline-flex items-center gap-1 px-2.5 py-1 rounded-full text-xs font-semibold bg-emerald-950/80 text-emerald-400 border border-emerald-700/60 shadow-sm">
            <CheckCircle2 className="w-3.5 h-3.5 text-emerald-400" />
            <span>Verified Genuine</span>
          </span>
        );
      case 'ACCESS_REQUIRED':
        return (
          <span className="inline-flex items-center gap-1 px-2.5 py-1 rounded-full text-xs font-semibold bg-amber-950/80 text-amber-300 border border-amber-700/60 shadow-sm">
            <Lock className="w-3.5 h-3.5 text-amber-400" />
            <span>Access / Credentials Required</span>
          </span>
        );
      case 'DOWNLOADED':
        return (
          <span className="inline-flex items-center gap-1 px-2.5 py-1 rounded-full text-xs font-semibold bg-blue-950/80 text-blue-400 border border-blue-700/60 shadow-sm">
            <HardDrive className="w-3.5 h-3.5 text-blue-400" />
            <span>Downloaded</span>
          </span>
        );
      case 'FAILED':
        return (
          <span className="inline-flex items-center gap-1 px-2.5 py-1 rounded-full text-xs font-semibold bg-rose-950/80 text-rose-400 border border-rose-700/60 shadow-sm">
            <AlertCircle className="w-3.5 h-3.5 text-rose-400" />
            <span>Verification Failed</span>
          </span>
        );
      default:
        return (
          <span className="inline-flex items-center gap-1 px-2.5 py-1 rounded-full text-xs font-semibold bg-slate-800 text-slate-400 border border-slate-700">
            <AlertTriangle className="w-3.5 h-3.5 text-slate-400" />
            <span>{status || 'Unverified'}</span>
          </span>
        );
    }
  };

  return (
    <div className="space-y-6">
      {/* Policy & Governance Banner */}
      <Card className="p-5 border-emerald-900/40 bg-gradient-to-r from-emerald-950/30 via-slate-900 to-cyan-950/30 relative overflow-hidden">
        <div className="flex flex-col md:flex-row md:items-center justify-between gap-4 relative z-10">
          <div className="flex items-start space-x-3.5">
            <div className="p-2.5 rounded-xl bg-emerald-500/10 border border-emerald-500/30 text-emerald-400 shrink-0">
              <ShieldCheck className="w-6 h-6" />
            </div>
            <div>
              <div className="flex items-center space-x-2">
                <h3 className="text-base font-bold text-white tracking-tight">
                  Authentic Medical Data Provenance & Verification
                </h3>
                <span className="px-2 py-0.5 rounded-full text-[10px] font-mono font-bold uppercase tracking-wider bg-emerald-500/20 text-emerald-300 border border-emerald-500/40">
                  Zero Synthetic Policy Active
                </span>
              </div>
              <p className="text-xs text-slate-300 mt-1 max-w-3xl leading-relaxed">
                All clinical models and reports operate exclusively on authenticated clinical research datasets: 
                <strong className="text-slate-100"> PTB-XL v1.0.3</strong>, 
                <strong className="text-slate-100"> MIMIC-IV Demo v2.2</strong>, 
                <strong className="text-slate-100"> NIH ChestX-ray14</strong>, and 
                <strong className="text-slate-100"> BraTS 2024</strong>. 
                Synthetic records are strictly prohibited from all evaluation and clinical reporting workflows.
              </p>
            </div>
          </div>
          <div className="flex items-center space-x-2 self-start md:self-auto shrink-0">
            <Button
              variant="secondary"
              size="sm"
              onClick={fetchDatasets}
              disabled={loading}
              className="text-xs font-semibold cursor-pointer"
            >
              <RefreshCw className={`w-3.5 h-3.5 ${loading ? 'animate-spin text-cyan-400' : 'text-slate-300'}`} />
              <span>Refresh Status</span>
            </Button>
          </div>
        </div>
      </Card>

      {/* Error notification if fetch failed */}
      {error && (
        <Card className="p-4 border-rose-900/60 bg-rose-950/30 text-rose-300 text-xs flex items-center space-x-3">
          <AlertCircle className="w-5 h-5 text-rose-400 shrink-0" />
          <span>Error loading datasets: {error}</span>
        </Card>
      )}

      {/* Datasets Grid */}
      <div className="grid grid-cols-1 md:grid-cols-2 gap-6">
        {datasets.map((dataset) => (
          <Card 
            key={dataset.dataset_id} 
            className="p-5 border-slate-800 hover:border-slate-700 transition-all flex flex-col justify-between space-y-4 bg-slate-900/70"
          >
            <div>
              {/* Header: Name, Modality & Verification Badge */}
              <div className="flex items-start justify-between gap-3 mb-2.5">
                <div>
                  <div className="flex items-center space-x-2">
                    <span className="text-xs font-mono font-bold text-cyan-400 uppercase tracking-wider">
                      {dataset.modality}
                    </span>
                    <span className="text-slate-600">•</span>
                    <span className="text-xs font-mono text-slate-400">
                      v{dataset.official_version}
                    </span>
                  </div>
                  <h4 className="text-base font-bold text-white mt-1 tracking-tight">
                    {dataset.name}
                  </h4>
                </div>
                {getStatusBadge(dataset.verification_status)}
              </div>

              {/* Description & Notes */}
              <p className="text-xs text-slate-300 line-clamp-2 mb-4 leading-relaxed">
                {dataset.notes || 'Official research dataset verified with cryptographic checksums.'}
              </p>

              {/* Metadata Grid */}
              <div className="grid grid-cols-2 gap-2 text-xs bg-slate-950/60 p-3 rounded-xl border border-slate-800/80 font-mono">
                <div>
                  <span className="text-[11px] text-slate-400 block font-sans">Verified Records</span>
                  <span className="font-semibold text-slate-200">
                    {dataset.record_count ? dataset.record_count.toLocaleString() : 'Pending'}
                  </span>
                </div>
                <div>
                  <span className="text-[11px] text-slate-400 block font-sans">Storage Footprint</span>
                  <span className="font-semibold text-slate-200">
                    {dataset.storage_size_mb ? `${dataset.storage_size_mb.toFixed(2)} MB` : '0 MB'}
                  </span>
                </div>
                <div>
                  <span className="text-[11px] text-slate-400 block font-sans">Files On Disk</span>
                  <span className="font-semibold text-slate-200">
                    {dataset.file_count || 0} files
                  </span>
                </div>
                <div>
                  <span className="text-[11px] text-slate-400 block font-sans">Provenance</span>
                  <span className="font-semibold text-emerald-400">
                    {dataset.provenance_status || 'AUTHENTIC'}
                  </span>
                </div>
              </div>

              {/* Source & License attribution */}
              <div className="mt-3 pt-3 border-t border-slate-800/60 flex items-center justify-between text-[11px] text-slate-400">
                <a 
                  href={dataset.source_url} 
                  target="_blank" 
                  rel="noopener noreferrer" 
                  className="inline-flex items-center gap-1 text-cyan-400 hover:text-cyan-300 transition-colors"
                >
                  <span>Official Release</span>
                  <ExternalLink className="w-3 h-3" />
                </a>
                <span className="truncate max-w-[200px]" title={dataset.license}>
                  {dataset.license}
                </span>
              </div>
            </div>

            {/* Actions: Verify Now and View Details */}
            <div className="pt-2 flex items-center justify-between gap-3 border-t border-slate-800/60">
              <span className="text-[10px] text-slate-500 font-mono">
                Last checked: {dataset.last_verified_at ? new Date(dataset.last_verified_at).toLocaleDateString() : 'Never'}
              </span>
              <div className="flex items-center space-x-2">
                <Button
                  variant="secondary"
                  size="sm"
                  onClick={() => handleViewDetails(dataset)}
                  className="text-xs cursor-pointer"
                >
                  <Eye className="w-3.5 h-3.5 text-slate-300" />
                  <span>Inspect</span>
                </Button>
                <Button
                  variant="default"
                  size="sm"
                  onClick={() => handleVerify(dataset.dataset_id)}
                  disabled={verifyingId === dataset.dataset_id}
                  isLoading={verifyingId === dataset.dataset_id}
                  className="text-xs font-semibold cursor-pointer"
                >
                  <FileCheck className="w-3.5 h-3.5 text-cyan-300" />
                  <span>Verify Now</span>
                </Button>
              </div>
            </div>
          </Card>
        ))}
      </div>

      {/* Dataset Details / Manifest Modal */}
      {detailModalOpen && (
        <div className="fixed inset-0 z-50 flex items-center justify-center p-4 bg-slate-950/80 backdrop-blur-sm animate-in fade-in duration-150">
          <div className="bg-slate-900 border border-slate-800 rounded-2xl max-w-3xl w-full max-h-[85vh] flex flex-col shadow-2xl overflow-hidden">
            {/* Modal Header */}
            <div className="p-5 border-b border-slate-800 flex items-center justify-between bg-slate-950/60">
              <div className="flex items-center space-x-3">
                <div className="p-2 rounded-xl bg-cyan-500/10 border border-cyan-500/30 text-cyan-400">
                  <Database className="w-5 h-5" />
                </div>
                <div>
                  <h3 className="text-base font-bold text-white">
                    {selectedDataset?.name} — Provenance & Verification
                  </h3>
                  <p className="text-xs text-slate-400 font-mono">
                    ID: {selectedDataset?.dataset_id} | Modality: {selectedDataset?.modality}
                  </p>
                </div>
              </div>
              <button
                onClick={() => setDetailModalOpen(false)}
                className="p-1.5 rounded-lg text-slate-400 hover:text-white hover:bg-slate-800 transition-colors cursor-pointer"
              >
                <X className="w-5 h-5" />
              </button>
            </div>

            {/* Modal Content */}
            <div className="p-6 overflow-y-auto space-y-5 text-xs text-slate-300">
              {modalLoading ? (
                <div className="py-12 text-center text-slate-400 space-y-2">
                  <RefreshCw className="w-8 h-8 animate-spin mx-auto text-cyan-400" />
                  <p>Loading dataset manifest and checksum audit trail...</p>
                </div>
              ) : (
                <>
                  {/* Status Strip */}
                  <div className="flex items-center justify-between p-3.5 rounded-xl bg-slate-950/80 border border-slate-800">
                    <div>
                      <span className="text-[11px] text-slate-400 block font-sans">Current Status</span>
                      <span className="text-sm font-bold text-white mt-0.5 inline-block">
                        {selectedDataset?.verification_status}
                      </span>
                    </div>
                    <div>
                      {getStatusBadge(selectedDataset?.verification_status)}
                    </div>
                  </div>

                  {/* Provenance Details */}
                  <div className="space-y-2">
                    <h5 className="font-bold text-white uppercase font-mono tracking-wider text-[11px]">
                      Provenance & Repository Metadata
                    </h5>
                    <div className="bg-slate-950/60 p-4 rounded-xl border border-slate-800/80 space-y-2 font-mono">
                      <div className="flex justify-between">
                        <span className="text-slate-400 font-sans">Source URL:</span>
                        <a 
                          href={selectedDataset?.source_url} 
                          target="_blank" 
                          rel="noopener noreferrer" 
                          className="text-cyan-400 hover:underline truncate max-w-md"
                        >
                          {selectedDataset?.source_url}
                        </a>
                      </div>
                      <div className="flex justify-between">
                        <span className="text-slate-400 font-sans">Official Release:</span>
                        <span className="text-slate-200">v{selectedDataset?.official_version}</span>
                      </div>
                      <div className="flex justify-between">
                        <span className="text-slate-400 font-sans">License:</span>
                        <span className="text-slate-200">{selectedDataset?.license}</span>
                      </div>
                      <div className="flex justify-between">
                        <span className="text-slate-400 font-sans">Local Path:</span>
                        <span className="text-slate-200">{selectedDataset?.local_path}</span>
                      </div>
                      <div className="flex justify-between">
                        <span className="text-slate-400 font-sans">Record Count:</span>
                        <span className="text-emerald-400">{selectedDataset?.record_count}</span>
                      </div>
                      <div className="flex justify-between">
                        <span className="text-slate-400 font-sans">Storage Footprint:</span>
                        <span className="text-slate-200">{selectedDataset?.storage_size_mb} MB ({selectedDataset?.file_count} files)</span>
                      </div>
                    </div>
                  </div>

                  {/* Special instructions for BraTS or restricted datasets */}
                  {selectedDataset?.dataset_id === 'brats_2024' && (
                    <div className="p-4 rounded-xl bg-amber-950/30 border border-amber-800/50 space-y-2">
                      <div className="flex items-center space-x-2 text-amber-300 font-bold">
                        <Lock className="w-4 h-4 text-amber-400" />
                        <span>Synapse User Authentication Required</span>
                      </div>
                      <p className="text-slate-300 text-[11px] leading-relaxed">
                        BraTS 2024 (Synapse ID <code className="text-amber-200">syn53708249</code>) requires an authenticated Synapse account and acceptance of the BraTS Data Use Agreement. 
                        In accordance with ethical clinical research protocols, synthetic data is strictly prohibited as a substitute.
                      </p>
                      <div className="bg-slate-950/80 p-3 rounded-lg border border-slate-800 font-mono text-[11px] text-slate-300">
                        1. Register at <span className="text-cyan-400">https://www.synapse.org/Synapse:syn53708249</span><br />
                        2. Accept the BraTS 2024 Challenge Terms<br />
                        3. Set environment variable: <span className="text-cyan-300">SYNAPSE_AUTH_TOKEN="&lt;token&gt;"</span><br />
                        4. Run: <span className="text-cyan-300">python scripts/datasets/download_brats.py</span>
                      </div>
                    </div>
                  )}

                  {/* Verification Notes */}
                  <div className="space-y-1">
                    <h5 className="font-bold text-white uppercase font-mono tracking-wider text-[11px]">
                      Verification & Audit Information
                    </h5>
                    <p className="text-slate-300 bg-slate-950/60 p-3 rounded-xl border border-slate-800 text-[11px] leading-relaxed">
                      {selectedDataset?.notes}
                    </p>
                  </div>
                </>
              )}
            </div>

            {/* Modal Footer */}
            <div className="p-4 border-t border-slate-800 flex items-center justify-between bg-slate-950/60">
              <span className="text-[10px] text-slate-400 font-mono">
                MedReport AI Real Data Governance
              </span>
              <div className="flex items-center space-x-2">
                <Button
                  variant="secondary"
                  size="sm"
                  onClick={() => setDetailModalOpen(false)}
                  className="cursor-pointer"
                >
                  Close
                </Button>
                <Button
                  variant="default"
                  size="sm"
                  onClick={() => handleVerify(selectedDataset?.dataset_id)}
                  disabled={verifyingId === selectedDataset?.dataset_id}
                  isLoading={verifyingId === selectedDataset?.dataset_id}
                  className="cursor-pointer font-bold"
                >
                  <FileCheck className="w-3.5 h-3.5 text-cyan-300" />
                  <span>Re-verify Dataset</span>
                </Button>
              </div>
            </div>
          </div>
        </div>
      )}
    </div>
  );
}


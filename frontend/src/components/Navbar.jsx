import React from "react";
import { Stethoscope, LogIn, LogOut, Shield } from "lucide-react";
import { Button } from "./ui/button";
import { getUser, clearSession } from "../auth";

export default function Navbar({ activeTab, setActiveTab, onLoginClick, user, setUser }) {
  const current = user || getUser();
  const tabs = [
    { id: "dashboard", label: "Dashboard" },
    { id: "examination", label: "Examination" },
    { id: "datasets", label: "Datasets" },
  ];

  return (
    <header className="border-b bg-white/90 backdrop-blur sticky top-0 z-40">
      <div className="max-w-7xl mx-auto px-4 py-3 flex items-center justify-between gap-4">
        <div className="flex items-center gap-2 font-semibold text-slate-900">
          <Stethoscope className="w-5 h-5 text-teal-600" />
          MedReport AI
          <span className="text-xs font-normal text-slate-400 ml-1">v2 research</span>
        </div>
        <nav className="flex gap-1">
          {tabs.map((t) => (
            <button
              key={t.id}
              onClick={() => setActiveTab(t.id)}
              className={`px-3 py-1.5 rounded-lg text-sm ${
                activeTab === t.id ? "bg-teal-50 text-teal-800 font-medium" : "text-slate-600 hover:bg-slate-50"
              }`}
            >
              {t.label}
            </button>
          ))}
        </nav>
        <div className="flex items-center gap-2">
          {current ? (
            <>
              <span className="text-xs text-slate-600 flex items-center gap-1">
                <Shield className="w-3.5 h-3.5" />
                {current.full_name || current.username}
                <span className="text-slate-400">({current.role})</span>
              </span>
              <Button
                variant="outline"
                size="sm"
                onClick={() => {
                  clearSession();
                  setUser?.(null);
                }}
              >
                <LogOut className="w-4 h-4 mr-1" /> Logout
              </Button>
            </>
          ) : (
            <Button size="sm" onClick={onLoginClick}>
              <LogIn className="w-4 h-4 mr-1" /> Login
            </Button>
          )}
        </div>
      </div>
    </header>
  );
}

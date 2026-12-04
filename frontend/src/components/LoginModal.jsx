import React, { useState } from "react";
import axios from "axios";
import { setSession } from "../auth";
import { Button } from "./ui/button";
import { Card } from "./ui/card";

export default function LoginModal({ open, onClose, onLoggedIn }) {
  const [username, setUsername] = useState("dr_smith");
  const [password, setPassword] = useState("Radiology2026!");
  const [error, setError] = useState("");
  const [loading, setLoading] = useState(false);

  if (!open) return null;

  const submit = async (e) => {
    e.preventDefault();
    setLoading(true);
    setError("");
    try {
      const res = await axios.post("/api/auth/login", { username, password });
      setSession(res.data.access_token, res.data.user);
      onLoggedIn?.(res.data.user);
      onClose?.();
    } catch (err) {
      setError(err?.response?.data?.detail || "Login failed");
    } finally {
      setLoading(false);
    }
  };

  return (
    <div className="fixed inset-0 z-50 flex items-center justify-center bg-black/50 p-4">
      <Card className="w-full max-w-md p-6 bg-white shadow-xl rounded-xl">
        <h2 className="text-xl font-semibold mb-1">Clinician Login</h2>
        <p className="text-sm text-slate-500 mb-4">
          Research prototype accounts. Set AUTH_ENFORCE=true on the API for mandatory auth.
        </p>
        <form onSubmit={submit} className="space-y-3">
          <label className="block text-sm">
            Username
            <input
              className="mt-1 w-full border rounded-lg px-3 py-2"
              value={username}
              onChange={(e) => setUsername(e.target.value)}
              autoComplete="username"
            />
          </label>
          <label className="block text-sm">
            Password
            <input
              type="password"
              className="mt-1 w-full border rounded-lg px-3 py-2"
              value={password}
              onChange={(e) => setPassword(e.target.value)}
              autoComplete="current-password"
            />
          </label>
          {error && <p className="text-sm text-red-600">{error}</p>}
          <div className="flex gap-2 justify-end pt-2">
            <Button type="button" variant="outline" onClick={onClose}>
              Cancel
            </Button>
            <Button type="submit" disabled={loading}>
              {loading ? "Signing in…" : "Sign in"}
            </Button>
          </div>
        </form>
        <p className="text-xs text-slate-400 mt-4">
          Demo: dr_smith / Radiology2026! · researcher_jane cannot approve reports.
        </p>
      </Card>
    </div>
  );
}

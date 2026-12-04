import React from 'react';

export function Badge({ children, variant = 'default', className = '', ...props }) {
  const base = 'inline-flex items-center gap-1.5 px-2.5 py-0.5 rounded-full text-xs font-semibold tracking-wide transition-colors border select-none';

  const variants = {
    default: 'bg-slate-800 text-slate-200 border-slate-700',
    primary: 'bg-cyan-950/80 text-cyan-300 border-cyan-800/80',
    secondary: 'bg-slate-800/60 text-slate-400 border-slate-700/60',
    success: 'bg-emerald-950/80 text-emerald-300 border-emerald-800/80',
    warning: 'bg-amber-950/80 text-amber-300 border-amber-800/80',
    destructive: 'bg-rose-950/80 text-rose-300 border-rose-800/80',
    info: 'bg-blue-950/80 text-blue-300 border-blue-800/80',
    outline: 'border-slate-700 text-slate-300 bg-transparent',
    neon: 'bg-cyan-500/10 text-cyan-400 border-cyan-500/30 shadow-[0_0_10px_rgba(6,182,212,0.15)]',
  };

  return (
    <span className={`${base} ${variants[variant] || variants.default} ${className}`} {...props}>
      {children}
    </span>
  );
}


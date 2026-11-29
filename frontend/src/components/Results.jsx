import { motion } from 'framer-motion'
import { AlertTriangle, CheckCircle2, Languages, HeartPulse } from 'lucide-react'

const ESI = ['ESI 1', 'ESI 2', 'ESI 3', 'ESI 4', 'ESI 5']
const ESI_COLORS = ['#ef4444', '#f97316', '#eab308', '#84cc16', '#38bdf8']
const pct = (x) => `${Math.round(x * 100)}%`

export function Gauge({ p, threshold, flagged }) {
  const R = 78, C = Math.PI * R, color = flagged ? '#fb7185' : '#34d399'
  return (
    <div className="relative mx-auto w-[240px]">
      <svg viewBox="0 0 200 118" className="w-full">
        <defs><linearGradient id="g" x1="0" x2="1"><stop offset="0%" stopColor="#34d399" /><stop offset="50%" stopColor="#fbbf24" /><stop offset="100%" stopColor="#fb7185" /></linearGradient></defs>
        <path d="M 22 100 A 78 78 0 0 1 178 100" fill="none" stroke="rgba(255,255,255,0.09)" strokeWidth="14" strokeLinecap="round" />
        <motion.path d="M 22 100 A 78 78 0 0 1 178 100" fill="none" stroke="url(#g)" strokeWidth="14" strokeLinecap="round"
          strokeDasharray={C} initial={{ strokeDashoffset: C }} animate={{ strokeDashoffset: C * (1 - p) }} transition={{ duration: 1, ease: 'easeOut' }} />
        {(() => { const a = Math.PI * (1 - threshold); const x1 = 100 + 66 * Math.cos(a), y1 = 100 - 66 * Math.sin(a), x2 = 100 + 90 * Math.cos(a), y2 = 100 - 90 * Math.sin(a)
          return <line x1={x1} y1={y1} x2={x2} y2={y2} stroke="white" strokeWidth="2.5" strokeLinecap="round" /> })()}
      </svg>
      <div className="absolute inset-x-0 bottom-0 text-center">
        <motion.div key={p} initial={{ opacity: 0, y: 6 }} animate={{ opacity: 1, y: 0 }} className="text-4xl font-semibold tracking-tight" style={{ color }}>{pct(p)}</motion.div>
        <div className="text-[11px] text-slate-400">probability critical · flag line {pct(threshold)}</div>
      </div>
    </div>
  )
}

export function Verdict({ r }) {
  const Icon = r.flagged ? AlertTriangle : CheckCircle2
  return (
    <div className={`flex items-start gap-3 rounded-xl border p-3.5 ${r.flagged ? 'border-rose-400/40 bg-rose-500/10 text-rose-100' : 'border-emerald-400/40 bg-emerald-500/10 text-emerald-100'}`}>
      <Icon size={22} className="mt-0.5 shrink-0" />
      <div>
        <div className="font-medium">{r.flagged ? 'Flag: possible critical patient. Route for urgent clinician review.' : 'Not flagged by the safety rule.'}</div>
        <div className="text-xs opacity-80">Clinician judgement is always required. At the {pct(r.alpha)} target the rule flags {pct(r.stats.flag)} of patients on MIMIC validation data, and {pct(r.stats.ppv)} of those flagged are critical.</div>
      </div>
    </div>
  )
}

export function ProbBars({ probs }) {
  return (
    <div className="space-y-2.5">
      {probs.map((p, i) => (
        <div key={i} className="flex items-center gap-3 text-sm">
          <div className="w-12 text-slate-300">{ESI[i]}</div>
          <div className="h-2.5 flex-1 overflow-hidden rounded-full bg-white/8">
            <motion.div className="h-full rounded-full" style={{ background: ESI_COLORS[i] }} initial={{ width: 0 }} animate={{ width: `${Math.max(p * 100, 0.6)}%` }} transition={{ duration: 0.9, delay: i * 0.06 }} />
          </div>
          <div className="w-11 text-right tabular-nums text-slate-200">{pct(p)}</div>
        </div>
      ))}
    </div>
  )
}

export function Neighbours({ rows, onHover }) {
  return (
    <div className="space-y-2">
      {rows.map((n, i) => (
        <motion.div key={n.complaint} initial={{ opacity: 0, x: -8 }} animate={{ opacity: 1, x: 0 }} transition={{ delay: i * 0.05 }}
          onMouseEnter={() => onHover(n.map_index)} onMouseLeave={() => onHover(null)}
          className="cursor-default rounded-xl border border-white/8 bg-white/4 p-2.5 transition hover:border-indigo-400/60 hover:bg-indigo-500/10">
          <div className="flex items-center justify-between gap-2">
            <div className="truncate text-sm font-medium text-slate-100">{n.complaint}</div>
            <div className="shrink-0 text-[11px] text-slate-400">match {Math.round(n.similarity * 100)}%</div>
          </div>
          <div className="mt-1.5 flex items-center gap-2 text-[11px] text-slate-400">
            <div className="h-1.5 flex-1 overflow-hidden rounded-full bg-white/8"><div className="h-full rounded-full" style={{ width: pct(n.critical_share), background: 'linear-gradient(90deg,#f59e0b,#ef4444)' }} /></div>
            <span className="w-24 text-right">{pct(n.critical_share)} critical · {n.cases.toLocaleString('en-US')} cases</span>
          </div>
        </motion.div>
      ))}
    </div>
  )
}

export function Vitals({ rows }) {
  const tone = { ok: 'border-emerald-400/30 bg-emerald-500/8 text-emerald-100', out: 'border-rose-400/50 bg-rose-500/12 text-rose-100', missing: 'border-white/10 bg-white/4 text-slate-400' }
  const name = { temperature: 'Temp', heartrate: 'Heart rate', resprate: 'Resp. rate', o2sat: 'SpO2', sbp: 'Systolic', dbp: 'Diastolic' }
  return (
    <div className="grid grid-cols-2 gap-2 sm:grid-cols-3">
      {rows.map((v) => (
        <div key={v.vital} className={`rounded-xl border p-2.5 ${tone[v.status]}`}>
          <div className="flex items-center gap-1 text-[11px] opacity-80"><HeartPulse size={11} />{name[v.vital]}</div>
          <div className="text-lg font-semibold">{v.value === null ? '—' : v.value}<span className="ml-1 text-xs font-normal opacity-70">{v.unit}</span></div>
          <div className="text-[10px] opacity-70">{v.status === 'out' ? 'out of range · ' : ''}ref {v.low}–{v.high}</div>
        </div>
      ))}
    </div>
  )
}

export function Language({ rows }) {
  return (
    <div>
      <div className="grid gap-2 sm:grid-cols-2">
        {rows.map((l) => (
          <div key={l.script} className="rounded-xl border border-white/8 bg-white/4 p-3">
            <div className="flex items-center justify-between text-[11px] uppercase tracking-wide text-slate-400"><span className="flex items-center gap-1"><Languages size={12} />{l.script}</span><span className={l.flagged ? 'text-rose-300' : 'text-emerald-300'}>{l.flagged ? 'flagged' : 'not flagged'}</span></div>
            <div className="mt-1 text-base text-slate-100">{l.text}</div>
            <div className="mt-1 text-xs text-slate-400">probability critical {pct(l.p_critical)}</div>
          </div>
        ))}
      </div>
      <p className="mt-2 text-[11px] text-slate-500">Rendered by a small hand-written lexicon: a synthetic robustness check, not real patient speech.</p>
    </div>
  )
}

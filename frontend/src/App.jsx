import { useEffect, useState } from 'react'
import { motion, AnimatePresence } from 'framer-motion'
import { Activity, Loader2, Search, ShieldAlert, Sparkles } from 'lucide-react'
import { getMap, predict, search } from './api'
import MapScene from './components/MapScene'
import { Gauge, Verdict, ProbBars, Neighbours, Vitals, Language } from './components/Results'
import { MicButton, SpeakButton } from './components/Voice'

const NORMAL = { temperature: '98.6', heartrate: '88', resprate: '18', o2sat: '98', sbp: '125', dbp: '78' }
const PRESETS = [
  { name: 'Chest pain · ambulance', text: 'chest pain, shortness of breath', v: { temperature: '98.6', heartrate: '112', resprate: '24', o2sat: '92', sbp: '138', dbp: '84' }, arrival: 'AMBULANCE' },
  { name: 'Ankle injury', text: 'ankle injury', v: NORMAL, arrival: 'WALK IN' },
  { name: 'Fever · cough', text: 'fever, cough', v: { temperature: '101.4', heartrate: '98', resprate: '20', o2sat: '96', sbp: '122', dbp: '76' }, arrival: 'WALK IN' },
  { name: 'Hinglish', text: 'seene mein dard, saans lene mein takleef', v: { temperature: '98.6', heartrate: '112', resprate: '24', o2sat: '92', sbp: '138', dbp: '84' }, arrival: 'WALK IN' },
  { name: 'हिन्दी', text: 'सीने में दर्द', v: { temperature: '98.6', heartrate: '104', resprate: '22', o2sat: '94', sbp: '132', dbp: '82' }, arrival: 'WALK IN' },
]
const VITAL_FIELDS = [['temperature', 'Temp (°F)'], ['heartrate', 'Heart rate'], ['resprate', 'Resp. rate'], ['o2sat', 'SpO2 (%)'], ['sbp', 'Systolic BP'], ['dbp', 'Diastolic BP']]

function Seg({ value, options, onChange }) {
  return (
    <div className="seg flex gap-1 rounded-xl border border-white/10 bg-white/5 p-1">
      {options.map(([v, label]) => <button type="button" key={v} className={value === v ? 'on' : ''} onClick={() => onChange(v)}>{label}</button>)}
    </div>
  )
}

const Card = ({ title, children, right, className = '' }) => (
  <motion.section initial={{ opacity: 0, y: 14 }} animate={{ opacity: 1, y: 0 }} className={`glass p-4 ${className}`}>
    {(title || right) && <div className="mb-3 flex items-center justify-between"><h2 className="text-sm font-medium tracking-wide text-slate-200">{title}</h2>{right}</div>}
    {children}
  </motion.section>
)

export default function App() {
  const [map, setMap] = useState(null)
  const [err, setErr] = useState('')
  const [text, setText] = useState(PRESETS[0].text)
  const [vit, setVit] = useState(PRESETS[0].v)
  const [arrival, setArrival] = useState('AMBULANCE')
  const [gender, setGender] = useState('M')
  const [alpha, setAlpha] = useState(0.05)
  const [busy, setBusy] = useState(false)
  const [res, setRes] = useState(null)
  const [explore, setExplore] = useState(null)
  const [q, setQ] = useState('')
  const [rotate, setRotate] = useState(true)
  const [hi, setHi] = useState(null)
  const [lang, setLang] = useState('en-IN')

  useEffect(() => { getMap().then(setMap).catch((e) => setErr('Backend not reachable. Start it with: python -m uvicorn dashboard.api:app --host 127.0.0.1 --port 8000. ' + e.message)) }, [])

  const run = async (override) => {
    setBusy(true); setErr('')
    const t = override?.text ?? text, v = override?.v ?? vit
    const body = { text: t, arrival: override?.arrival ?? arrival, gender, alpha }
    Object.keys(NORMAL).forEach((k) => { body[k] = v[k] === '' || v[k] === undefined ? null : Number(v[k]) })
    try { const r = await predict(body); setRes(r); setExplore(null) } catch (e) { setErr('Request failed: ' + e.message) } finally { setBusy(false) }
  }
  const usePreset = (p) => { setText(p.text); setVit(p.v); setArrival(p.arrival); run(p) }
  const doSearch = async (e) => {
    e.preventDefault(); if (!q.trim()) return
    try { const r = await search(q); setExplore({ position: r.position, neighbours: r.neighbours.slice(0, 10), flagged: false }); setRes(null) } catch (e2) { setErr('Search failed: ' + e2.message) }
  }
  // deep link for demos and figures: /?preset=0 runs the first example automatically
  useEffect(() => {
    const i = new URLSearchParams(window.location.search).get('preset')
    if (map && i !== null && PRESETS[i]) usePreset(PRESETS[i])
  }, [map])
  const mapQuery = res ?{ position: res.position, neighbours: res.neighbours, flagged: res.flagged } : explore

  return (
    <div className="mx-auto max-w-7xl px-4 py-6 text-slate-100">
      <header className="mb-5 flex flex-wrap items-center justify-between gap-3">
        <div className="flex items-center gap-3">
          <div className="flex h-11 w-11 items-center justify-center rounded-2xl bg-gradient-to-br from-indigo-500 to-fuchsia-500 shadow-lg shadow-indigo-500/30"><Activity size={22} /></div>
          <div>
            <h1 className="text-xl font-semibold tracking-tight">TriageSafe <span className="font-normal text-slate-400">research demo</span></h1>
            <p className="text-xs text-slate-400">Retrieval-augmented ESI prediction with a conformal safety threshold</p>
          </div>
        </div>
        <span className="flex items-center gap-1.5 rounded-full border border-amber-400/40 bg-amber-500/10 px-3 py-1 text-xs text-amber-200"><ShieldAlert size={13} />Not a medical device · not clinical advice</span>
      </header>

      {err && <div className="mb-4 rounded-xl border border-rose-400/40 bg-rose-500/10 p-3 text-sm text-rose-100">{err}</div>}

      <div className="grid gap-5 lg:grid-cols-[380px_1fr]">
        <aside className="lg:sticky lg:top-4 lg:self-start">
          <Card title="Patient at triage">
            <form onSubmit={(e) => { e.preventDefault(); run() }} className="space-y-3.5">
              <div className="flex flex-wrap gap-1.5">{PRESETS.map((p) => <button type="button" key={p.name} className="chip" onClick={() => usePreset(p)}>{p.name}</button>)}</div>
              <div>
                <div className="mb-1 flex items-center justify-between"><span className="label !mb-0">Chief complaint · English, Hindi or Hinglish</span><MicButton onText={setText} lang={lang} setLang={setLang} /></div>
                <input className="field" value={text} onChange={(e) => setText(e.target.value)} placeholder="e.g. chest pain, shortness of breath" maxLength={200} />
              </div>
              <div className="grid grid-cols-2 gap-2.5">
                {VITAL_FIELDS.map(([k, label]) => (
                  <div key={k}><label className="label">{label}</label><input className="field" inputMode="decimal" placeholder="not measured" value={vit[k]} onChange={(e) => setVit({ ...vit, [k]: e.target.value })} /></div>
                ))}
              </div>
              <div><span className="label">Arrival</span><Seg value={arrival} onChange={setArrival} options={[['WALK IN', 'Walk-in'], ['AMBULANCE', 'Ambulance'], ['OTHER', 'Other']]} /></div>
              <div className="grid grid-cols-2 gap-2.5">
                <div><span className="label">Gender</span><Seg value={gender} onChange={setGender} options={[['F', 'F'], ['M', 'M']]} /></div>
                <div><span className="label">Miss target</span><Seg value={alpha} onChange={setAlpha} options={[[0.05, '5%'], [0.1, '10%']]} /></div>
              </div>
              <button disabled={busy || !text.trim()} className="flex w-full items-center justify-center gap-2 rounded-xl bg-gradient-to-r from-indigo-500 to-violet-500 py-2.5 font-medium shadow-lg shadow-indigo-500/30 transition hover:brightness-110 disabled:opacity-50">
                {busy ? <Loader2 size={17} className="animate-spin" /> : <Sparkles size={17} />} {busy ? 'Analysing…' : 'Run safety check'}
              </button>
            </form>
          </Card>
        </aside>

        <main className="space-y-5">
          <Card title="Complaint embedding map" right={
            <form onSubmit={doSearch} className="flex items-center gap-1.5"><div className="relative"><Search size={13} className="absolute left-2.5 top-2.5 text-slate-400" />
              <input value={q} onChange={(e) => setQ(e.target.value)} placeholder="find similar complaints…" className="field !py-1.5 !pl-7 text-xs" style={{ width: 190 }} /></div></form>}>
            {map ? <MapScene map={map} query={mapQuery} highlight={hi} rotate={rotate} onToggleRotate={() => setRotate((r) => !r)} />
              : <div className="flex h-[520px] items-center justify-center text-slate-400"><Loader2 className="mr-2 animate-spin" />Loading map…</div>}
            {map && <p className="mt-2 text-[11px] text-slate-500">{map.x.length.toLocaleString('en-US')} frequent complaints from {map.train_rows.toLocaleString('en-US')} training stays. Each dot is one complaint; nearby dots mean similar things, in any language. Layout: {map.layout}.</p>}
          </Card>

          <AnimatePresence mode="popLayout">
            {res && (
              <motion.div key="res" initial={{ opacity: 0 }} animate={{ opacity: 1 }} className="space-y-5">
                <div className="grid gap-5 md:grid-cols-2">
                  <Card title="Safety verdict" right={<SpeakButton result={res} />}>
                    <Gauge p={res.p_critical} threshold={res.threshold} flagged={res.flagged} />
                    <div className="mt-3"><Verdict r={res} /></div>
                  </Card>
                  <Card title="Probability per urgency level"><ProbBars probs={res.probs} /><p className="mt-3 text-[11px] text-slate-500">ESI 1 is most urgent. The flag uses ESI 1 + ESI 2.</p></Card>
                </div>
                <div className="grid gap-5 md:grid-cols-2">
                  <Card title="What the model consulted"><Neighbours rows={res.neighbours} onHover={setHi} /><p className="mt-2 text-[11px] text-slate-500">Most similar frequent past complaints (at least 20 cases each) and how those cases turned out. Hover to see them on the map.</p></Card>
                  <div className="space-y-5">
                    <Card title="Vitals check"><Vitals rows={res.vitals} /><p className="mt-2 text-[11px] text-slate-500">Simple reference ranges for display, not the model's rules.</p></Card>
                    <Card title="Language check"><Language rows={res.language} /></Card>
                  </div>
                </div>
              </motion.div>
            )}
          </AnimatePresence>
          {!res && <Card><p className="text-sm text-slate-400">Pick an example or type a complaint on the left and press <b>Run safety check</b>. The model looks up similar past complaints, adds the vitals, and says whether the patient should be flagged for urgent review.</p></Card>}
        </main>
      </div>
      <footer className="mt-8 text-center text-[11px] text-slate-500">Trained on MIMIC-IV-ED (credentialed data; only aggregates are shown, never patient records). Threshold calibrated on MIMIC validation data: recalibrate with local labels before any other hospital. Research use only.</footer>
    </div>
  )
}

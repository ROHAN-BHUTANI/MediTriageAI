import { useEffect, useRef, useState } from 'react'
import { Mic, MicOff, Volume2, VolumeX } from 'lucide-react'

// Opt-in voice features. Dictation uses the browser's Web Speech API (Chrome/Edge send audio to the browser vendor's speech service);
// read-out uses local text-to-speech. Nothing is sent to our own server except the text you submit.
const SR = typeof window !== 'undefined' ? window.SpeechRecognition || window.webkitSpeechRecognition : null

export function MicButton({ onText, lang, setLang }) {
  const [on, setOn] = useState(false)
  const [err, setErr] = useState('')
  const rec = useRef(null)
  useEffect(() => () => rec.current?.stop(), [])
  const toggle = () => {
    if (!SR) return
    if (on) { rec.current?.stop(); return }
    const r = new SR()
    r.lang = lang
    r.interimResults = true
    r.onresult = (e) => onText(Array.from(e.results).map((x) => x[0].transcript).join(' '))
    r.onerror = (e) => { setErr(e.error || 'error'); setOn(false) }
    r.onend = () => setOn(false)
    setErr('')
    rec.current = r
    r.start()
    setOn(true)
  }
  return (
    <div className="flex items-center gap-1.5">
      <select value={lang} onChange={(e) => setLang(e.target.value)} className="rounded-lg border border-white/10 bg-white/6 px-1.5 py-1 text-[11px] text-slate-200">
        <option value="en-IN">English (IN)</option><option value="hi-IN">हिन्दी</option><option value="en-US">English (US)</option>
      </select>
      <button type="button" onClick={toggle} disabled={!SR}
        title={SR ? "Dictate the complaint. Privacy: your browser's speech service processes the audio (Chrome/Edge: sent to the vendor)." : 'Speech recognition is not supported in this browser'}
        className={`relative flex h-8 w-8 items-center justify-center rounded-full border transition ${on ? 'border-rose-400 bg-rose-500/30 text-rose-100' : 'border-white/15 bg-white/6 text-slate-200 hover:bg-white/12'} disabled:opacity-40`}>
        {on && <span className="absolute inset-0 rounded-full border border-rose-400" style={{ animation: 'pulseRing 1.2s ease-out infinite' }} />}
        {SR ? (on ? <Mic size={15} /> : <Mic size={15} />) : <MicOff size={15} />}
      </button>
      {err && <span className="text-[10px] text-rose-300">{err}</span>}
    </div>
  )
}

export function speechText(r) {
  const lvl = r.probs.indexOf(Math.max(...r.probs)) + 1
  const top = r.neighbours[0]
  return `Probability critical ${Math.round(r.p_critical * 100)} percent. ${r.flagged ? 'Flagged for urgent clinician review.' : 'Not flagged by the safety rule.'} Most likely E S I level ${lvl}.` +
    (top ? ` Most similar past complaint: ${top.complaint}.` : '') + ' Research demo only, not medical advice.'
}

export function SpeakButton({ result }) {
  const [on, setOn] = useState(false)
  const ok = typeof window !== 'undefined' && 'speechSynthesis' in window
  const click = () => {
    if (!ok) return
    if (on) { window.speechSynthesis.cancel(); setOn(false); return }
    const u = new SpeechSynthesisUtterance(speechText(result))
    u.onend = () => setOn(false)
    window.speechSynthesis.cancel()
    window.speechSynthesis.speak(u)
    setOn(true)
  }
  return (
    <button type="button" onClick={click} disabled={!ok} className="flex items-center gap-1.5 rounded-full border border-white/15 bg-white/6 px-3 py-1.5 text-xs text-slate-100 hover:bg-white/12 disabled:opacity-40">
      {on ? <VolumeX size={14} /> : <Volume2 size={14} />} {on ? 'Stop' : 'Read result aloud'}
    </button>
  )
}

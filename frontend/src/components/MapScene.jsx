import { useEffect, useMemo, useRef, useState } from 'react'
import { Canvas, useFrame } from '@react-three/fiber'
import { OrbitControls, Html, Line } from '@react-three/drei'
import * as THREE from 'three'
import { Pause, Play } from 'lucide-react'

const S = 1.0
const GREEN = new THREE.Color('#22c55e'), AMBER = new THREE.Color('#f59e0b'), RED = new THREE.Color('#ef4444')
const heat = (t) => (t < 0.5 ? GREEN.clone().lerp(AMBER, t * 2) : AMBER.clone().lerp(RED, (t - 0.5) * 2))

function Cloud({ map, onHover }) {
  const ref = useRef()
  useEffect(() => {
    const d = new THREE.Object3D()
    map.x.forEach((_, i) => {
      d.position.set(map.x[i] * S, map.y[i] * S, map.z[i] * S)
      d.scale.setScalar(0.028 + 0.016 * Math.log10(map.n[i]))
      d.updateMatrix()
      ref.current.setMatrixAt(i, d.matrix)
      ref.current.setColorAt(i, heat(map.crit[i]))
    })
    ref.current.instanceMatrix.needsUpdate = true
    ref.current.instanceColor.needsUpdate = true
  }, [map])
  return (
    <instancedMesh ref={ref} args={[null, null, map.x.length]} onPointerOver={(e) => { e.stopPropagation(); onHover(e.instanceId) }} onPointerOut={() => onHover(null)}>
      <sphereGeometry args={[1, 10, 10]} />
      <meshBasicMaterial toneMapped={false} transparent opacity={0.92} />
    </instancedMesh>
  )
}

function Query({ pos, flagged }) {
  const core = useRef(), ring = useRef()
  useFrame(({ clock }) => {
    const t = clock.getElapsedTime()
    if (core.current) core.current.scale.setScalar(0.07 + 0.012 * Math.sin(t * 4))
    if (ring.current) { const k = (t % 1.4) / 1.4; ring.current.scale.setScalar(0.1 + k * 0.32); ring.current.material.opacity = 0.6 * (1 - k) }
  })
  const color = flagged ? '#fb7185' : '#38bdf8'
  return (
    <group position={pos}>
      <mesh ref={core}><sphereGeometry args={[1, 24, 24]} /><meshBasicMaterial color="#ffffff" toneMapped={false} /></mesh>
      <mesh ref={ring}><sphereGeometry args={[1, 24, 24]} /><meshBasicMaterial color={color} transparent opacity={0.5} depthWrite={false} toneMapped={false} /></mesh>
      <mesh scale={0.16}><sphereGeometry args={[1, 24, 24]} /><meshBasicMaterial color={color} transparent opacity={0.18} depthWrite={false} toneMapped={false} /></mesh>
    </group>
  )
}

export default function MapScene({ map, query, highlight, rotate, onToggleRotate }) {
  const [hover, setHover] = useState(null)
  const P = (i) => [map.x[i] * S, map.y[i] * S, map.z[i] * S]
  const qpos = useMemo(() => (query ? query.position.map((v) => v * S) : null), [query])
  const nbs = query ? query.neighbours.map((n) => n.map_index) : []
  return (
    <div className="relative h-[520px] w-full overflow-hidden rounded-2xl">
      <Canvas camera={{ position: [0, 0, 5.2], fov: 50 }} dpr={[1, 2]}>
        <Cloud map={map} onHover={setHover} />
        {nbs.map((i) => (
          <mesh key={i} position={P(i)} scale={highlight === i ? 0.11 : 0.065}>
            <sphereGeometry args={[1, 16, 16]} />
            <meshBasicMaterial color="#ffffff" transparent opacity={highlight === i ? 0.9 : 0.35} depthWrite={false} toneMapped={false} />
          </mesh>
        ))}
        {qpos && nbs.map((i) => <Line key={'l' + i} points={[qpos, P(i)]} color={highlight === i ? '#ffffff' : '#818cf8'} lineWidth={highlight === i ? 2 : 0.8} transparent opacity={highlight === i ? 0.95 : 0.4} />)}
        {qpos && <Query pos={qpos} flagged={query.flagged} />}
        {hover !== null && (
          <Html position={P(hover)} center zIndexRange={[20, 0]} style={{ pointerEvents: 'none' }}>
            <div className="-translate-y-8 whitespace-nowrap rounded-lg border border-white/15 bg-slate-900/90 px-2.5 py-1.5 text-xs shadow-xl">
              <div className="font-medium text-white">{map.label[hover]}</div>
              <div className="text-slate-300">{map.n[hover].toLocaleString('en-US')} cases · {Math.round(map.crit[hover] * 100)}% critical</div>
            </div>
          </Html>
        )}
        <OrbitControls enablePan={false} enableDamping autoRotate={rotate} autoRotateSpeed={0.9} minDistance={2.5} maxDistance={9} />
      </Canvas>
      <div className="pointer-events-none absolute left-4 top-4 text-xs text-slate-300/80">Drag to rotate · scroll to zoom · hover a dot</div>
      <button onClick={onToggleRotate} className="absolute right-4 top-4 flex items-center gap-1.5 rounded-full border border-white/15 bg-slate-900/70 px-3 py-1.5 text-xs text-slate-100 hover:bg-slate-800">
        {rotate ? <Pause size={13} /> : <Play size={13} />} {rotate ? 'Pause' : 'Rotate'}
      </button>
      <div className="pointer-events-none absolute bottom-4 left-4 flex items-center gap-2 text-[11px] text-slate-300">
        <span>rarely critical</span>
        <div className="h-2 w-28 rounded-full" style={{ background: 'linear-gradient(90deg,#22c55e,#f59e0b,#ef4444)' }} />
        <span>often critical</span>
      </div>
    </div>
  )
}

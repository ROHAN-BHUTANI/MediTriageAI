const j = async (r) => {
  if (!r.ok) throw new Error((await r.text()).slice(0, 300))
  return r.json()
}
export const getMap = () => fetch('/api/map').then(j)
export const predict = (body) =>
  fetch('/api/predict', { method: 'POST', headers: { 'Content-Type': 'application/json' }, body: JSON.stringify(body) }).then(j)
export const search = (q) => fetch('/api/search?q=' + encodeURIComponent(q)).then(j)

// The original camera looks from (3, 1, 12) toward the center of the tank.
export function orbitCamera(canvas, invalidate) {
  const initialDistance = Math.hypot(3, 1, 12)
  const pointers = new Map()
  let distance, yaw, pitch
  function reset() {
    distance = initialDistance
    yaw = Math.atan2(3, 12)
    pitch = Math.asin(1 / distance)
    invalidate()
  }
  reset()

  function zoom(factor) {
    distance = Math.max(2, Math.min(36, distance * factor))
    invalidate()
  }

  canvas.addEventListener('wheel', event => {
    event.preventDefault()
    zoom(Math.exp(event.deltaY * (event.deltaMode ? 0.04 : 0.001)))
  }, { passive: false })
  canvas.addEventListener('dblclick', reset)
  canvas.addEventListener('pointerdown', event => {
    canvas.setPointerCapture(event.pointerId)
    pointers.set(event.pointerId, event)
  })
  canvas.addEventListener('lostpointercapture', event => pointers.delete(event.pointerId))
  canvas.addEventListener('pointermove', event => {
    const prev = pointers.get(event.pointerId)
    if (!prev) return
    pointers.set(event.pointerId, event)
    if (pointers.size === 1) {
      yaw -= (event.clientX - prev.clientX) * 0.006
      pitch += (event.clientY - prev.clientY) * 0.006
      pitch = Math.max(-1.55, Math.min(1.55, pitch))
      invalidate()
    } else if (pointers.size === 2) {
      const other = [...pointers.values()].find(p => p !== event)
      const span = p => Math.max(1, Math.hypot(other.clientX - p.clientX, other.clientY - p.clientY))
      zoom(span(prev) / span(event))
    }
  })

  return (width, height, scale) => {
    const s = Math.sin(yaw), c = Math.cos(yaw)
    const t = Math.sin(pitch), u = Math.cos(pitch)
    const aspect = width / height
    const f = Math.min(1, aspect * 1.05) / Math.tan(5 * Math.PI / 180)
    return new Float32Array([
      c, 0, -s, f / aspect,
      -s * t, u, -c * t, f,
      s * u, t, c * u, distance,
      3 * scale / width, 3 * scale / height, 0, 0
    ])
  }
}


/// <reference types="vite/client" />
import { useEffect, useMemo, useState } from 'react'

const API_BASE = (import.meta.env.VITE_API_BASE_URL || 'http://127.0.0.1:8000').replace(/\/+$/, '')

const LIVE_MODELS = [
  { id: 'ecmwf_ifs025', name: 'ECMWF IFS', kind: 'Global NWP', color: '#c9b99a' },
  { id: 'ecmwf_aifs025_single', name: 'ECMWF AIFS', kind: 'AI / ML', color: '#78d0c3' },
  { id: 'gfs_seamless', name: 'GFS', kind: 'Global NWP', color: '#8b95a1' },
  { id: 'icon_seamless', name: 'ICON', kind: 'Global NWP', color: '#9fb4d9' },
  { id: 'ukmo_seamless', name: 'UKMO · NCUM', kind: 'Unified Model', color: '#b69fd1' },
  { id: 'jma_seamless', name: 'JMA', kind: 'Global NWP', color: '#7fbf6a' },
] as const

const VARS = {
  rain: { key: 'precipitation_sum', label: 'Rainfall', unit: 'mm' },
  temp: { key: 'temperature_2m_max', label: 'Max temp', unit: '°C' },
  wind: { key: 'wind_speed_10m_max', label: 'Max wind', unit: 'km/h' },
} as const
type VarKey = keyof typeof VARS

type Place = {
  name: string
  admin1?: string | null
  country?: string | null
  country_code?: string | null
  timezone?: string | null
  latitude: number
  longitude: number
}

type GeocodeApiResponse = {
  query: string
  count: number
  results: Place[]
}

type DailyBlendedPoint = {
  date: string
  blended: number | null
  lower: number | null
  upper: number | null
  spread: number | null
  available_models: number
}

type VariableForecastApi = {
  variable: { id: string; api_key: string; label: string; unit: string }
  weights: Record<string, number>
  models: Record<string, (number | null)[]>
  blended: DailyBlendedPoint[]
}

type ForecastApiResponse = {
  latitude: number
  longitude: number
  elevation: number | null
  timezone: string | null
  retrieved_at: string
  forecast_days: number
  dates: string[]
  blending_method: string
  variables: Record<VarKey, VariableForecastApi>
}

class ApiHttpError extends Error {
  constructor(message: string) {
    super(message)
    this.name = 'ApiHttpError'
  }
}

async function extractErrorDetail(response: Response): Promise<string> {
  try {
    const body = (await response.json()) as { detail?: unknown }
    if (typeof body?.detail === 'string' && body.detail.trim()) return body.detail
    if (Array.isArray(body?.detail) && body.detail.length > 0) {
      const messages = body.detail
        .map((item) => (typeof item === 'object' && item !== null && 'msg' in item && typeof item.msg === 'string' ? item.msg : null))
        .filter((msg): msg is string => Boolean(msg))
      if (messages.length > 0) return messages.join('; ')
    }
  } catch {
    // Fall back to HTTP status message if upstream error body is not JSON.
  }
  return `Forecast service returned an error (HTTP ${response.status}).`
}

const PRESETS: Place[] = [
  { name: 'Guwahati', admin1: 'Assam', country: 'India', latitude: 26.18, longitude: 91.75 },
  { name: 'Mumbai', admin1: 'Maharashtra', country: 'India', latitude: 19.07, longitude: 72.88 },
  { name: 'Chennai', admin1: 'Tamil Nadu', country: 'India', latitude: 13.08, longitude: 80.27 },
  { name: 'New Delhi', admin1: 'Delhi', country: 'India', latitude: 28.61, longitude: 77.21 },
  { name: 'Bhubaneswar', admin1: 'Odisha', country: 'India', latitude: 20.3, longitude: 85.82 },
]

function Chart({ rows, series, unit, labels }: { rows: (number | null)[][]; series: DailyBlendedPoint[]; unit: string; labels: string[] }) {
  const W = 720, H = 280, P = { l: 40, r: 16, t: 16, b: 32 }
  const all = [
    ...rows.flat(),
    ...series.map((s) => s.blended),
    ...series.map((s) => s.lower),
    ...series.map((s) => s.upper),
  ].filter((v): v is number => v != null)
  const lo = all.length ? Math.min(0, ...all) : 0
  const hi = Math.max(all.length ? Math.max(...all) : 1, 1) * 1.1
  const x = (d: number) => P.l + (d / Math.max(series.length - 1, 1)) * (W - P.l - P.r)
  const y = (v: number) => P.t + (1 - (v - lo) / (hi - lo)) * (H - P.t - P.b)
  const path = (pts: (number | null)[]) => pts.map((v, d) => (v == null ? '' : `${d && pts[d - 1] != null ? 'L' : 'M'}${x(d)},${y(v)}`)).join('')

  // Build shaded model-spread band across contiguous non-null segments so null days never inject NaN.
  const bandSegments: string[] = []
  let segment: { d: number; lo: number; hi: number }[] = []
  const flushSegment = () => {
    if (segment.length === 0) return
    if (segment.length === 1) {
      const p = segment[0]
      bandSegments.push(`M${x(p.d)},${y(p.hi)}L${x(p.d)},${y(p.lo)}Z`)
    } else {
      const top = segment.map((p, idx) => `${idx ? 'L' : 'M'}${x(p.d)},${y(p.hi)}`).join('')
      const bot = [...segment].reverse().map((p) => `L${x(p.d)},${y(p.lo)}`).join('')
      bandSegments.push(`${top}${bot}Z`)
    }
    segment = []
  }
  series.forEach((s, d) => {
    if (s.lower != null && s.upper != null) {
      segment.push({ d, lo: s.lower, hi: s.upper })
    } else {
      flushSegment()
    }
  })
  flushSegment()
  const band = bandSegments.join(' ')

  const ticks = Array.from({ length: 5 }, (_, i) => lo + ((hi - lo) * i) / 4)
  return (
    <svg viewBox={`0 0 ${W} ${H}`} className="h-auto w-full" role="img" aria-label={`7-day multi-model forecast in ${unit}`}>
      {ticks.map((t) => (
        <g key={t}>
          <line x1={P.l} x2={W - P.r} y1={y(t)} y2={y(t)} stroke="var(--line)" />
          <text x={P.l - 8} y={y(t) + 3} textAnchor="end" className="fill-faint font-mono text-[10px]">{Math.round(t)}</text>
        </g>
      ))}
      {band && <path d={band} fill="var(--saffron)" opacity="0.1" />}
      {rows.map((r, i) => <path key={i} d={path(r)} fill="none" stroke={LIVE_MODELS[i].color} strokeWidth="1.25" opacity="0.6" />)}
      <path d={path(series.map((s) => s.blended))} fill="none" stroke="var(--saffron)" strokeWidth="3" strokeLinecap="round" strokeLinejoin="round" />
      {series.map((s, d) => (
        <g key={d}>
          {s.blended != null && (
            <circle cx={x(d)} cy={y(s.blended)} r="4" fill="var(--ink)" stroke="var(--saffron)" strokeWidth="2" />
          )}
          <text x={x(d)} y={H - 10} textAnchor="middle" className="fill-dim font-mono text-[10px]">{labels[d]}</text>
        </g>
      ))}
    </svg>
  )
}

export function Analysis() {
  const [place, setPlace] = useState<Place>(PRESETS[0])
  const [q, setQ] = useState('')
  const [hits, setHits] = useState<Place[]>([])
  const [data, setData] = useState<ForecastApiResponse | null>(null)
  const [state, setState] = useState<'loading' | 'ok' | 'error'>('loading')
  const [errorMessage, setErrorMessage] = useState<string | null>(null)
  const [v, setV] = useState<VarKey>('rain')

  useEffect(() => {
    if (q.trim().length < 2) return setHits([])
    const c = new AbortController()
    const t = setTimeout(() => {
      fetch(`${API_BASE}/api/v1/weather/geocode?name=${encodeURIComponent(q)}&count=6&language=en`, { signal: c.signal })
        .then((r) => {
          if (!r.ok) throw new Error()
          return r.json() as Promise<GeocodeApiResponse>
        })
        .then((j) => setHits(j.results ?? []))
        .catch(() => {
          if (!c.signal.aborted) setHits([])
        })
    }, 250)
    return () => { clearTimeout(t); c.abort() }
  }, [q])

  useEffect(() => {
    const c = new AbortController()
    setState('loading')
    setErrorMessage(null)
    const url = `${API_BASE}/api/v1/weather/forecast?latitude=${place.latitude}&longitude=${place.longitude}&forecast_days=7`
    fetch(url, { signal: c.signal })
      .then(async (r) => {
        if (!r.ok) throw new ApiHttpError(await extractErrorDetail(r))
        return (await r.json()) as ForecastApiResponse
      })
      .then((j) => {
        setData(j)
        setState('ok')
      })
      .catch((e: unknown) => {
        if (e instanceof Error && e.name === 'AbortError') return
        setData(null)
        setErrorMessage(
          e instanceof ApiHttpError
            ? e.message
            : "Couldn't reach the forecast service. Check your connection and try another location."
        )
        setState('error')
      })
    return () => c.abort()
  }, [place])

  const labels = useMemo(
    () =>
      data?.dates.map((t) =>
        (t.includes('T') ? new Date(t) : new Date(`${t}T00:00:00`)).toLocaleDateString('en-IN', {
          weekday: 'short',
          day: 'numeric',
        })
      ) ?? [],
    [data]
  )

  const insights = useMemo(() => {
    if (!data) return null
    const rain = data.variables.rain.blended
    const temp = data.variables.temp.blended
    const wind = data.variables.wind.blended
    const rainModels = data.variables.rain.models

    const validRain = rain.map((s, i) => ({ s, i })).filter(({ s }) => s.blended != null)
    const total = validRain.length ? validRain.reduce((a, { s }) => a + s.blended!, 0) : null
    const peak = validRain.length
      ? validRain.reduce((best, entry) => (entry.s.blended! > rain[best].blended! ? entry.i : best), validRain[0].i)
      : null

    const validTemps = temp.map((s) => s.blended).filter((x): x is number => x != null)
    const tmax = validTemps.length ? Math.max(...validTemps) : null

    const validWinds = wind.map((s) => s.blended).filter((x): x is number => x != null)
    const wmax = validWinds.length ? Math.max(...validWinds) : null

    const cur = data.variables[v].blended
    const validCur = cur.filter((s) => s.blended != null && s.lower != null && s.upper != null)
    let agree: number | null = null
    if (validCur.length > 0) {
      const spread = validCur.reduce((a, s) => a + (s.spread ?? s.upper! - s.lower!), 0) / validCur.length
      const ref = Math.max(validCur.reduce((a, s) => a + Math.abs(s.blended!), 0) / validCur.length, v === 'rain' ? 5 : 1)
      agree = Math.max(5, Math.min(99, Math.round(100 - (spread / ref) * (v === 'rain' ? 25 : 60))))
    }

    // IMD operational thresholds
    const alerts: { level: string; color: string; text: string }[] = []
    rain.forEach((s, i) => {
      if (s.blended != null && s.blended >= 115.6) {
        alerts.push({ level: 'Red', color: 'var(--color-storm)', text: `Very heavy rainfall · ${s.blended.toFixed(0)} mm on ${labels[i]}` })
      } else if (s.blended != null && s.blended >= 64.5) {
        alerts.push({ level: 'Orange', color: 'var(--saffron)', text: `Heavy rainfall · ${s.blended.toFixed(0)} mm on ${labels[i]}` })
      } else if (s.upper != null && s.upper >= 64.5) {
        const exceeding = LIVE_MODELS.filter((m) => {
          const val = rainModels[m.id]?.[i]
          return val != null && val >= 64.5
        }).length
        alerts.push({ level: 'Watch', color: '#d8c35a', text: `Heavy rain possible on ${labels[i]} — ${exceeding} model(s) exceed 64.5 mm` })
      }
    })
    temp.forEach((s, i) => {
      if (s.blended != null && s.blended >= 40) {
        alerts.push({
          level: s.blended >= 45 ? 'Red' : 'Orange',
          color: s.blended >= 45 ? 'var(--color-storm)' : 'var(--saffron)',
          text: `Heat-wave conditions · ${s.blended.toFixed(1)}°C on ${labels[i]}`,
        })
      }
    })
    wind.forEach((s, i) => {
      if (s.blended != null && s.blended >= 62) {
        alerts.push({ level: 'Orange', color: 'var(--saffron)', text: `Gale-force winds · ${s.blended.toFixed(0)} km/h on ${labels[i]}` })
      }
    })

    const wetDays = validRain.filter(({ s }) => s.blended! >= 2.5).length
    let summary: string
    if (total == null) {
      summary = 'Forecast values are unavailable for the selected location because all upstream models returned missing data.'
    } else if (total < 5) {
      summary = tmax != null
        ? `A largely dry week, with ${total.toFixed(1)} mm expected in total. Highs peak near ${tmax.toFixed(0)}°C.`
        : `A largely dry week, with ${total.toFixed(1)} mm expected in total.`
    } else {
      const tempWindParts: string[] = []
      if (tmax != null) tempWindParts.push(`Highs up to ${tmax.toFixed(0)}°C`)
      if (wmax != null) tempWindParts.push(`gusty winds to ${wmax.toFixed(0)} km/h`)
      const tail = tempWindParts.length ? ` ${tempWindParts.join(', ')}.` : ''
      summary = `${wetDays} rainy day${wetDays === 1 ? '' : 's'} ahead (IMD ≥ 2.5 mm), ${total.toFixed(0)} mm in total, heaviest on ${labels[peak!]} at ${rain[peak!].blended!.toFixed(0)} mm.${tail}`
    }
    return { total, peak, tmax, wmax, agree, alerts, summary }
  }, [data, labels, v])

  const pick = (p: Place) => { setPlace(p); setQ(''); setHits([]) }
  const cur = data?.variables[v]
  const curRows = useMemo(
    () => (data && cur ? LIVE_MODELS.map((m) => cur.models[m.id] ?? data.dates.map(() => null)) : []),
    [data, cur]
  )
  const curWeights = useMemo(
    () => (cur ? LIVE_MODELS.map((m) => cur.weights[m.id] ?? 0) : []),
    [cur]
  )
  const maxWeight = curWeights.length ? Math.max(...curWeights, 0) : 0
  const top = maxWeight > 0 ? curWeights.indexOf(maxWeight) : 0

  return (
    <section id="live" className="border-t border-line px-5 py-24 md:px-10 lg:py-32">
      <div className="mx-auto max-w-[1320px]">
        <div className="mb-12 grid gap-6 lg:grid-cols-[220px_1fr]">
          <div className="label flex gap-3 pt-3"><span className="text-saffron">Live</span><span>Location analysis</span></div>
          <div className="flex flex-wrap items-end justify-between gap-8">
            <h2 className="font-display text-[clamp(2.4rem,5vw,4.6rem)] leading-[0.95] tracking-[-0.01em]">Any place. Six models.<br /><em>One blended answer.</em></h2>
            <div className="relative w-full max-w-sm">
              <label className="label mb-2 block" htmlFor="loc">Enter a location</label>
              <input id="loc" value={q} onChange={(e) => setQ(e.target.value)} onKeyDown={(e) => e.key === 'Enter' && hits[0] && pick(hits[0])} placeholder="Search a city, town or district…" autoComplete="off"
                className="w-full rounded-full border border-paper/20 bg-transparent px-5 py-3 text-[15px] outline-none transition placeholder:text-faint focus:border-saffron" />
              {hits.length > 0 && (
                <ul className="absolute inset-x-0 top-full z-20 mt-2 overflow-hidden rounded-2xl border border-line bg-ink-2 shadow-2xl">
                  {hits.map((h, i) => (
                    <li key={i}><button onClick={() => pick(h)} className="flex w-full justify-between gap-4 px-5 py-3 text-left text-sm transition hover:bg-paper/5">
                      <span>{h.name}<span className="text-dim">{h.admin1 ? `, ${h.admin1}` : ''}</span></span>
                      <span className="font-mono text-[11px] text-faint">{h.country}</span>
                    </button></li>
                  ))}
                </ul>
              )}
            </div>
          </div>
        </div>

        <div className="mb-6 flex flex-wrap items-center gap-2 lg:ml-[244px]">
          {PRESETS.map((p) => (
            <button key={p.name} onClick={() => pick(p)} className={`rounded-full border px-3.5 py-1.5 text-sm transition ${p.name === place.name ? 'border-paper bg-paper text-ink' : 'border-line text-dim hover:text-paper'}`}>{p.name}</button>
          ))}
        </div>

        <div className="overflow-hidden rounded-2xl border border-line bg-ink-2">
          <div className="flex flex-wrap items-center justify-between gap-4 border-b border-line px-6 py-5 md:px-8">
            <div>
              <div className="font-display text-3xl md:text-4xl">{place.name}<span className="text-dim">{place.admin1 ? `, ${place.admin1}` : ''}</span></div>
              <div className="mt-1 font-mono text-[11px] text-faint">{place.latitude.toFixed(2)}°, {place.longitude.toFixed(2)}° {data?.elevation != null ? `· ${data.elevation.toFixed(0)} m elev.` : ''} · 7-day · Open-Meteo</div>
            </div>
            <div className="flex rounded-full border border-line p-1">
              {(Object.keys(VARS) as VarKey[]).map((k) => (
                <button key={k} onClick={() => setV(k)} className={`rounded-full px-4 py-1.5 text-xs transition ${k === v ? 'bg-paper text-ink' : 'text-dim hover:text-paper'}`}>{VARS[k].label}</button>
              ))}
            </div>
          </div>

          {state === 'error' && <div className="px-8 py-24 text-center text-dim">{errorMessage ?? "Couldn't reach the forecast service. Check your connection and try another location."}</div>}
          {state === 'loading' && !data && <div className="px-8 py-24 text-center"><span className="label animate-pulse">Fetching six model runs…</span></div>}

          {state !== 'error' && data && cur && insights && (
            <div className={`transition-opacity duration-300 ${state === 'loading' ? 'opacity-40' : ''}`}>
              <div className="grid grid-cols-2 gap-px bg-line md:grid-cols-4">
                {[
                  ['7-day rainfall', insights.total != null ? `${insights.total.toFixed(1)}` : '—', 'mm blended'],
                  ['Peak rain day', insights.peak != null ? labels[insights.peak] : '—', insights.peak != null && data.variables.rain.blended[insights.peak]?.blended != null ? `${data.variables.rain.blended[insights.peak].blended!.toFixed(1)} mm` : '—'],
                  ['Hottest', insights.tmax != null ? insights.tmax.toFixed(1) : '—', '°C max'],
                  ['Model agreement', insights.agree != null ? `${insights.agree}%` : '—', VARS[v].label.toLowerCase()],
                ].map(([k, val, s]) => (
                  <div key={k} className="bg-ink-2 px-6 py-6 md:px-8">
                    <div className="label">{k}</div>
                    <div className="mt-2 font-display text-4xl md:text-5xl">{val}</div>
                    <div className="mt-1 text-sm text-dim">{s}</div>
                  </div>
                ))}
              </div>

              <div className="grid gap-px bg-line lg:grid-cols-[1.6fr_1fr]">
                <div className="bg-ink-2 p-6 md:p-8">
                  <div className="mb-4 flex flex-wrap items-center justify-between gap-3">
                    <span className="label">{VARS[v].label} · {VARS[v].unit}</span>
                    <span className="flex items-center gap-4 text-xs text-dim">
                      <span className="flex items-center gap-2"><span className="h-[3px] w-5 rounded bg-saffron" />Blended</span>
                      <span className="flex items-center gap-2"><span className="h-3 w-5 rounded-sm bg-saffron/15" />Model spread</span>
                    </span>
                  </div>
                  <Chart rows={curRows} series={cur.blended} unit={VARS[v].unit} labels={labels} />
                  <div className="mt-6 overflow-x-auto">
                    <table className="w-full min-w-[560px] font-mono text-[11px]">
                      <thead><tr className="text-faint"><th className="py-2 text-left font-normal">Model</th>{labels.map((l) => <th key={l} className="py-2 text-right font-normal">{l.split(' ')[0]}</th>)}</tr></thead>
                      <tbody>
                        {LIVE_MODELS.map((m, i) => (
                          <tr key={m.id} className="border-t border-line text-dim">
                            <td className="py-2"><span className="mr-2 inline-block h-2 w-2 rounded-full" style={{ background: m.color }} />{m.name}</td>
                            {curRows[i].map((x, d) => <td key={d} className="py-2 text-right tabular-nums">{x == null ? '—' : x.toFixed(v === 'rain' ? 1 : 0)}</td>)}
                          </tr>
                        ))}
                        <tr className="border-t border-saffron/40 text-saffron">
                          <td className="py-2">Blended</td>
                          {cur.blended.map((s, d) => <td key={d} className="py-2 text-right tabular-nums">{s.blended == null ? '—' : s.blended.toFixed(v === 'rain' ? 1 : 0)}</td>)}
                        </tr>
                      </tbody>
                    </table>
                  </div>
                </div>

                <div className="flex flex-col bg-ink-2">
                  <div className="border-b border-line p-6 md:p-8">
                    <div className="label mb-3">Analyst summary</div>
                    <p className="text-[15px] leading-relaxed text-paper/85">{insights.summary}</p>
                  </div>
                  <div className="border-b border-line p-6 md:p-8">
                    <div className="label mb-4 flex justify-between"><span>Learned weights</span><span>{VARS[v].label}</span></div>
                    <div className="space-y-3">
                      {LIVE_MODELS.map((m, i) => (
                        <div key={m.id} className="grid grid-cols-[96px_1fr_44px] items-center gap-3 text-xs">
                          <span className={maxWeight > 0 && i === top ? 'text-paper' : 'text-dim'}>{m.name}</span>
                          <div className="h-1.5 rounded-full bg-paper/5"><div className="h-full rounded-full transition-all duration-700" style={{ width: `${maxWeight > 0 ? (curWeights[i] / maxWeight) * 100 : 0}%`, background: m.color }} /></div>
                          <span className="text-right font-mono tabular-nums">{(curWeights[i] * 100).toFixed(1)}%</span>
                        </div>
                      ))}
                    </div>
                    <p className="mt-4 text-xs leading-relaxed text-faint">
                      {maxWeight > 0
                        ? `${LIVE_MODELS[top].name} leads this week: it tracks the ensemble consensus most closely, adjusted by prior skill.`
                        : 'Consensus weights unavailable: fewer than two models reported overlapping days.'}
                    </p>
                  </div>
                  <div className="flex-1 p-6 md:p-8">
                    <div className="label mb-4">Risk & alerts · IMD thresholds</div>
                    {insights.alerts.length ? (
                      <ul className="space-y-3">
                        {insights.alerts.slice(0, 5).map((a, i) => (
                          <li key={i} className="flex gap-3 text-sm"><span className="mt-1.5 h-2 w-2 shrink-0 rounded-sm" style={{ background: a.color }} /><span><span className="font-mono text-[11px] uppercase tracking-wider text-dim">{a.level} · </span>{a.text}</span></li>
                        ))}
                      </ul>
                    ) : <p className="text-sm text-dim">No heavy-rain, heat-wave or gale thresholds crossed in the blended forecast.</p>}
                  </div>
                </div>
              </div>
            </div>
          )}
        </div>
      </div>
    </section>
  )
}

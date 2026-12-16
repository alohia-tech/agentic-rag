import { useCallback, useEffect, useRef, useState, type DragEvent } from 'react'
import { api, uploadDocument, type Doc } from '@/lib/api'
import { supabase } from '@/lib/supabase'
import TopNav from '@/components/TopNav'

const BADGE: Record<Doc['status'], string> = {
  pending: 'bg-neutral-200 text-neutral-700',
  processing: 'bg-amber-100 text-amber-800',
  completed: 'bg-green-100 text-green-800',
  failed: 'bg-red-100 text-red-800',
}

const toDoc = (r: Record<string, unknown>): Doc => ({
  id: r.id as string,
  filename: r.filename as string,
  status: r.status as Doc['status'],
  error: (r.error as string | null) ?? null,
  chunk_count: (r.chunk_count as number) ?? 0,
  size_bytes: (r.size_bytes as number | null) ?? null,
  created_at: r.created_at as string,
})

export default function Documents() {
  const [docs, setDocs] = useState<Doc[]>([])
  const [error, setError] = useState<string | null>(null)
  const [notices, setNotices] = useState<string[]>([])
  const [dragging, setDragging] = useState(false)
  const [uploading, setUploading] = useState(false)
  const [confirmId, setConfirmId] = useState<string | null>(null)
  const input = useRef<HTMLInputElement>(null)

  const load = useCallback(async () => setDocs(await api<Doc[]>('/api/documents')), [])

  useEffect(() => {
    load().catch((e) => setError(String(e)))
    // Live status updates via Supabase Realtime (RLS limits events to this user's rows)
    const channel = supabase
      .channel('documents-status')
      .on('postgres_changes', { event: '*', schema: 'public', table: 'documents' }, (p) => {
        if (p.eventType === 'DELETE') {
          const id = (p.old as { id?: string }).id
          if (id) setDocs((d) => d.filter((x) => x.id !== id))
        } else {
          const doc = toDoc(p.new)
          setDocs((d) => (d.some((x) => x.id === doc.id) ? d.map((x) => (x.id === doc.id ? doc : x)) : [doc, ...d]))
        }
      })
      .subscribe()
    return () => {
      supabase.removeChannel(channel)
    }
  }, [load])

  // Safety net: if Realtime isn't delivering, poll while anything is still in progress
  const inProgress = docs.some((d) => d.status === 'pending' || d.status === 'processing')
  useEffect(() => {
    if (!inProgress) return
    const t = setInterval(() => load().catch(() => {}), 4000)
    return () => clearInterval(t)
  }, [inProgress, load])

  async function upload(files: FileList | File[]) {
    setError(null)
    setNotices([])
    setUploading(true)
    for (const file of Array.from(files)) {
      try {
        const { document: doc, message } = await uploadDocument(file)
        // Same record -> replace the row (update/retry/unchanged), never add a second one
        setDocs((d) => (d.some((x) => x.id === doc.id) ? d.map((x) => (x.id === doc.id ? doc : x)) : [doc, ...d]))
        setNotices((n) => [...n, `${file.name}: ${message}`])
      } catch (e) {
        setError(`${file.name}: ${e instanceof Error ? e.message : String(e)}`)
      }
    }
    setUploading(false)
  }

  function onDrop(e: DragEvent) {
    e.preventDefault()
    setDragging(false)
    if (e.dataTransfer.files.length) upload(e.dataTransfer.files)
  }

  async function remove(id: string) {
    setConfirmId(null)
    try {
      await api(`/api/documents/${id}`, { method: 'DELETE' })
      setDocs((d) => d.filter((x) => x.id !== id))
    } catch (e) {
      setError(String(e))
    }
  }

  return (
    <div className="flex h-screen flex-col">
      <TopNav />
      <main className="mx-auto w-full max-w-3xl flex-1 overflow-y-auto p-6">
        <div
          data-testid="dropzone"
          onDragOver={(e) => { e.preventDefault(); setDragging(true) }}
          onDragLeave={() => setDragging(false)}
          onDrop={onDrop}
          onClick={() => input.current?.click()}
          className={`cursor-pointer rounded-lg border-2 border-dashed p-10 text-center text-sm ${dragging ? 'border-blue-500 bg-blue-50' : 'border-neutral-300'}`}
        >
          {uploading ? 'Uploading…' : 'Drag and drop .pdf, .docx, .md or .txt files here, or click to choose'}
          <input
            ref={input}
            type="file"
            accept=".md,.txt,.pdf,.docx"
            multiple
            hidden
            onChange={(e) => e.target.files && upload(e.target.files)}
          />
        </div>
        {error && <p role="alert" className="mt-3 text-sm text-red-600">{error}</p>}
        {notices.map((n) => (
          <p key={n} data-testid="upload-notice" className="mt-3 rounded bg-blue-50 px-3 py-2 text-sm text-blue-800">{n}</p>
        ))}

        <ul className="mt-6 divide-y rounded-lg border" aria-label="Documents">
          {docs.length === 0 && <li className="p-4 text-sm text-neutral-500">No documents yet.</li>}
          {docs.map((d) => (
            <li key={d.id} className="flex items-center gap-3 p-3 text-sm">
              <span className="flex-1 truncate">
                {d.filename}
                {d.status === 'completed' && <span className="ml-2 text-xs text-neutral-500">{d.chunk_count} chunks</span>}
                {d.status === 'failed' && d.error && <span className="block text-xs text-red-600">{d.error}</span>}
              </span>
              <span className={`rounded px-2 py-0.5 text-xs ${BADGE[d.status]}`}>{d.status}</span>
              {confirmId === d.id ? (
                <span className="flex gap-1">
                  <button className="rounded bg-red-600 px-2 py-0.5 text-xs text-white" onClick={() => remove(d.id)}>Confirm delete</button>
                  <button className="rounded border px-2 py-0.5 text-xs" onClick={() => setConfirmId(null)}>Cancel</button>
                </span>
              ) : (
                <button className="rounded border px-2 py-0.5 text-xs" onClick={() => setConfirmId(d.id)}>Delete</button>
              )}
            </li>
          ))}
        </ul>
      </main>
    </div>
  )
}

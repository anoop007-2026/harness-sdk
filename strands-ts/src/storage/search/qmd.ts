import type { Storage, StorageSearchResult } from '../storage.js'
import type { SearchStrategy } from './types.js'

import { STOP_WORDS } from './keyword.js'

/** Configuration for {@link QmdSearchStrategy}. */
export interface QmdSearchStrategyConfig {
  /** Path to the SQLite database file for the QMD index. Defaults to `.<dir>-qmd.sqlite` alongside the storage directory. */
  dbPath?: string
}

/**
 * BM25 full-text search strategy powered by QMD.
 *
 * Maintains a SQLite-backed inverted index over the storage contents and uses
 * BM25 scoring for relevance ranking. Significantly more accurate than naive
 * token-overlap for natural-language queries — accounts for term frequency,
 * inverse document frequency, and document length normalization.
 *
 * Works with {@link LocalFileStorage} — reads `baseDir` from the storage instance
 * to know where files live on disk.
 *
 * Requires `@tobilu/qmd` as a peer dependency.
 *
 * @example
 * ```typescript
 * import { QmdSearchStrategy } from '@strands-agents/sdk/storage/search/qmd'
 *
 * // Pass to a memory store or storage that accepts a search strategy:
 * const store = new FileMemoryStore({ search: new QmdSearchStrategy() })
 *
 * // Consumer just calls storage.search():
 * const results = await store.search('authentication flow')
 * ```
 */
export class QmdSearchStrategy implements SearchStrategy {
  private _store: QmdStore | undefined
  private _storagePath: string | undefined
  private readonly _config: QmdSearchStrategyConfig

  constructor(config?: QmdSearchStrategyConfig) {
    this._config = config ?? {}
  }

  /**
   * Searches stored content using BM25 full-text search.
   *
   * Triggers a re-index of the backing filesystem before searching to ensure
   * results reflect the latest writes. For high-throughput workloads, prefer
   * calling {@link update} on a schedule rather than relying on per-search sync.
   *
   * @param storage - A LocalFileStorage instance (reads `baseDir` for the index path)
   * @param query - Natural-language search query
   * @returns Matched keys with BM25 relevance scores, ranked best-first
   * @throws Error if storage is not a filesystem storage or `@tobilu/qmd` is not installed
   */
  async search(storage: Storage, query: string): Promise<StorageSearchResult[]> {
    const store = await this._ensureStore(storage)
    await store.update()
    const ftsQuery = buildOrQuery(query)
    if (!ftsQuery) return []
    const results = await store.searchLex(ftsQuery)
    return results.map((result) => ({
      key: result.path,
      score: Math.abs(result.score) / (1 + Math.abs(result.score)),
    }))
  }

  /**
   * Re-indexes the backing storage directory without performing a search.
   *
   * @param storage - A LocalFileStorage instance
   */
  async update(storage: Storage): Promise<void> {
    const store = await this._ensureStore(storage)
    await store.update()
  }

  /**
   * Closes the QMD store and releases resources (SQLite connection).
   */
  async close(): Promise<void> {
    if (this._store) {
      await this._store.close()
      this._store = undefined
      this._storagePath = undefined
    }
  }

  private async _ensureStore(storage: Storage): Promise<QmdStore> {
    const storagePath = this._resolveStoragePath(storage)
    if (this._store && this._storagePath === storagePath) return this._store
    if (this._store) await this.close()

    let createStore: QmdCreateStore
    try {
      ;({ createStore } = await (import('@tobilu/qmd' as string) as Promise<{ createStore: QmdCreateStore }>))
    } catch {
      throw new Error('QmdSearchStrategy requires @tobilu/qmd — install it with: npm install @tobilu/qmd')
    }
    const { resolve, dirname, basename } = await import('node:path')
    const { mkdir } = await import('node:fs/promises')
    const resolvedPath = resolve(storagePath)
    await mkdir(resolvedPath, { recursive: true })
    const dbPath = this._config.dbPath ?? resolve(dirname(resolvedPath), `.${basename(resolvedPath)}-qmd.sqlite`)

    this._store = await createStore({
      dbPath,
      config: {
        collections: {
          storage: { path: resolvedPath, pattern: '**/*' },
        },
      },
    })
    this._storagePath = storagePath
    return this._store
  }

  private _resolveStoragePath(storage: Storage): string {
    const baseDir = (storage as Storage & { baseDir?: string }).baseDir
    if (typeof baseDir === 'string') return baseDir
    throw new Error('QmdSearchStrategy requires a FileSystemStorage (e.g. LocalFileStorage)')
  }
}

type QmdCreateStore = (config: {
  dbPath: string
  config: { collections: Record<string, { path: string; pattern: string }> }
}) => Promise<QmdStore>

interface QmdStore {
  update(): Promise<unknown>
  close(): Promise<void>
  searchLex(query: string): Promise<Array<{ path: string; score: number }>>
}

function buildOrQuery(query: string): string | null {
  const terms = query
    .replace(/[?.,!;:'"()[\]{}]/g, '')
    .split(/\s+/)
    .filter((word) => word.length > 1 && !STOP_WORDS.has(word.toLowerCase()))
    .map((word) => word.replace(/[^\p{L}\p{N}'_]/gu, '').toLowerCase())
    .filter((word) => word.length > 1)
  if (terms.length === 0) return null
  return terms.map((term) => `"${term}"*`).join(' OR ')
}

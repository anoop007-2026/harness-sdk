/**
 * Shared content encoding/decoding for stashed and offloaded content.
 *
 * @internal
 */

import { ImageBlock, VideoBlock, DocumentBlock } from '../types/media.js'
import type { ImageFormat, VideoFormat, DocumentFormat } from '../types/media.js'
import type { JSONValue } from '../types/json.js'

/**
 * Extracts the subtype from a MIME content type (e.g. 'image/png' → 'png').
 * Returns the full string if no '/' is present.
 *
 * @internal
 */
export function mimeSubtype(contentType: string): string {
  const slashIndex = contentType.indexOf('/')
  return slashIndex === -1 ? contentType : contentType.slice(slashIndex + 1)
}

/**
 * Decodes stored bytes + content type back to a value suitable for tool result injection.
 * Text and JSON are returned as primitives; binary media types are reconstructed as
 * native content blocks (ImageBlock, VideoBlock, DocumentBlock).
 *
 * @param content - Raw stored bytes
 * @param contentType - MIME type of the stored content
 * @param reference - Storage reference key (used as document name for DocumentBlock)
 * @returns Decoded content suitable for tool callback return
 *
 * @internal
 */
export function decodeStoredContent(content: Uint8Array, contentType: string, reference: string): JSONValue {
  if (contentType.startsWith('text/')) {
    return new TextDecoder().decode(content)
  }
  if (contentType === 'application/json') {
    const text = new TextDecoder().decode(content)
    try {
      return JSON.parse(text) as JSONValue
    } catch {
      return text
    }
  }
  if (contentType.startsWith('image/')) {
    const format = mimeSubtype(contentType)
    return new ImageBlock({ format: format as ImageFormat, source: { bytes: content } }) as unknown as JSONValue
  }
  if (contentType.startsWith('video/')) {
    const format = mimeSubtype(contentType)
    return new VideoBlock({ format: format as VideoFormat, source: { bytes: content } }) as unknown as JSONValue
  }
  if (contentType.startsWith('application/')) {
    const format = mimeSubtype(contentType)
    return new DocumentBlock({
      format: format as DocumentFormat,
      name: reference,
      source: { bytes: content },
    }) as unknown as JSONValue
  }
  return new TextDecoder('utf-8', { fatal: false }).decode(content)
}

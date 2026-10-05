import { KeyValueList } from '../../ui/KeyValueList'
import { formatFeatureValue } from '../../lib/format/features'

/** The observable feature vector exactly as served, in the backend's order. */
export function FeatureVector({ entries, label }: { entries: Array<[string, number | boolean | null | undefined]>; label: string }) {
  return (
    <KeyValueList
      label={label}
      items={entries.map(([name, value]) => {
        const f = formatFeatureValue(name, value)
        return { key: name, value: f.text, mono: true, hint: f.hint, muted: value === null || value === undefined }
      })}
    />
  )
}

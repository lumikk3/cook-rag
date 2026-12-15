// 与后端 src/cookrag/common/models.py 对齐的类型定义

export interface Citation {
  dish_id: string
  display_name: string
  source_path: string
  step_index: number | null
  /** kb=本地菜谱库（可打开抽屉）；web=联网检索（外链、需标注未核实） */
  source?: 'kb' | 'web'
  url?: string | null
}

export interface ClarifyOption {
  label: string
  value: string
}

export type ProfileKind = 'dislike' | 'allergy' | 'like' | 'diet' | 'cuisine'

export interface ProfileItem {
  id: number
  user_id: string
  kind: ProfileKind | string
  kind_label?: string
  value: string
  norm: string
  confidence: number
  source: string
  evidence: string
  hits: number
  /** manual=用户自己定的，inferred=系统从对话里猜的 */
  origin?: 'manual' | 'inferred'
  /** active=生效中，pending=等你点头，rejected=你否掉了，muted=别再提 */
  status?: 'active' | 'pending' | 'rejected' | 'muted'
  decided_at?: string | null
  created_at: string
  last_seen_at: string
}

export interface TasteZone {
  uid: string
  user_id: string
  items: ProfileItem[]
  manual: ProfileItem[]
  inferred: ProfileItem[]
  stats: { manual: number; inferred: number; pending: number }
}

// ---- 今天吃什么 ----
export interface SpinDish {
  dish_id: string
  name: string
  category: string[]
  time_minutes: number | null
  difficulty: number | null
  ingredients: string[]
  why: { dim: string; text: string }[]
  weight: number
  line: string
  source: { corpus: string; path: string; label: string; dish_id: string }
}

export interface SpinResult {
  dice: number
  answers: Record<string, string>
  opening: string
  dishes: SpinDish[]
  excluded: string[]
  relaxed: string[]
  avoided_previous?: boolean
  repeat_relaxed?: boolean
  pool_size: number
  elapsed_ms: number
}

// ---- 审计 ----
export interface AuditRow {
  id: number
  ts: string
  uid: string
  action: string
  target: string
  result: 'ok' | 'denied' | 'error' | string
  status_code: number | null
  latency_ms: number | null
  ip: string
  ua: string
  trace_id: string
  detail: Record<string, unknown>
}

export interface ErrorBody {
  code: string
  message: string
  retryable: boolean
}

export interface Envelope<T> {
  ok: boolean
  data: T | null
  error: ErrorBody | null
  trace_id: string
  degraded: boolean
}

export interface Ingredient {
  name: string
  amount: number | null
  unit: string | null
  group: string
  optional: boolean
  raw: string
}

export interface Step {
  index: number
  action: string
  duration_minutes: number | null
  heat: string | null
  doneness: string | null
}

export interface Recipe {
  dish_id: string
  name: string
  display_name: string
  category: string[]
  cuisine: string[]
  flavor: string[]
  servings: number | null
  time_minutes: number | null
  difficulty: number | null
  tools: string[]
  ingredients: Ingredient[]
  steps: Step[]
  tips: string[]
  intro: string
  source_path: string
}

export interface ReadyCheck {
  ok: boolean
  latency_ms: number | null
  mode: string | null
  error: string | null
}

export interface Readyz {
  checks: Record<string, ReadyCheck>
}

export interface AdminInfo {
  version: string
  offline_mode: boolean
  recipe_count: number
  embed: { dim: number; model: string }
}

export interface DishBrief {
  dish_id: string
  name: string
  category: string[]
}

// ---- 知识库目录（#/library）----
export interface LibraryItem {
  dish_id: string
  name: string
  category: string
  /** tips 类条目的子目录：advanced / learn */
  tips_sub: string | null
  time_minutes: number | null
  difficulty: number | null
  intro: string
  kind: 'dish' | 'tips'
}

export interface LibraryGroup {
  key: string
  label: string
  count: number
  items: LibraryItem[]
}

export interface LibraryIndex {
  total: number
  dish_count: number
  tips_count: number
  category_labels: Record<string, string>
  tips_sub_labels: Record<string, string>
  groups: LibraryGroup[]
}

export interface LibraryDoc extends LibraryItem {
  source_path: string
  resolved_path: string | null
  /** 知识库原件正文；文件缺失时为 null */
  markdown: string | null
  exists: boolean
  chars: number
  meta: {
    servings: number | null
    time_minutes: number | null
    difficulty: number | null
    ingredient_count: number
    step_count: number
    sha256: string
  }
}

// ---- SSE 事件 ----
export type ChatEvent =
  | { event: 'intent'; data: { phase?: string; type?: string; confidence?: number; entities?: Record<string, unknown>; resolved_query?: string | null } }
  | { event: 'citation'; data: { citations: Citation[]; source?: 'kb' | 'web' } }
  | { event: 'delta'; data: { text: string } }
  | { event: 'clarify'; data: { question: string; options: ClarifyOption[] } }
  | { event: 'hint'; data: { dish: string; text: string } }
  | { event: 'source'; data: { source: 'kb' | 'web'; phase?: 'searching' | 'done'; count?: number; note?: string } }
  | { event: 'image'; data: { image_id: string; thumb_url: string; hint?: string; vision?: Record<string, unknown> } }
  | { event: 'done'; data: { degraded: boolean; clarify?: boolean; source?: 'kb' | 'web' } }
  | { event: 'error'; data: ErrorBody }

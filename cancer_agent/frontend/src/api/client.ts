/** 后端 API 类型契约 + 请求封装。与 backend/app/schemas.py 对应。 */

export interface Health { status: string; mode: 'llm' | 'local'; ems_threshold: number; version: string }
export interface Sample { id: string; title: string; modality: string; desc: string }
export interface Step { k: string; label: string; detail: string }

export interface Nodule {
  id: number; center_voxel: number[]; diameter_mm: number; volume_mm3: number;
  mean_hu: number; confidence: number; malignancy: number; texture: string; risk: string;
}
export interface DrugResponse { drug: string; target: string; ems: number; responder: boolean }

export interface CTResult {
  modality: 'lung_ct'; backend: string; shape: number[]; spacing: number[];
  n_nodules: number; nodules: Nodule[]; overall_risk: string; note: string;
}
export interface PathologyResult {
  modality: 'pathology'; backend: string; n_patches: number; tumor_fraction: number;
  gene_summary: Record<string, number>; drug_responses: DrugResponse[]; recommended: string[]; note: string;
}

export interface DiagnoseResponse {
  modality: 'lung_ct' | 'pathology';
  modality_label: string; paper: string;
  result: CTResult | PathologyResult;
  preview: string; preview_slice: number | null;
  steps: Step[]; report: string; source: string; elapsed_ms: number; agent_mode: 'llm' | 'local';
}
export interface ChatResponse { answer: string; mode: 'llm' | 'local' }

async function handle<T>(res: Response): Promise<T> {
  if (!res.ok) {
    let detail = `HTTP ${res.status}`;
    try { const j = await res.json(); detail = j.detail || j.error || detail; } catch { /* noop */ }
    throw new Error(detail);
  }
  return res.json() as Promise<T>;
}

export const api = {
  health: () => fetch('/api/health').then(handle<Health>),
  samples: () => fetch('/api/samples').then((r) => handle<{ samples: Sample[] }>(r)).then((d) => d.samples),

  diagnoseSample: (sample: string, question: string) =>
    fetch('/api/diagnose/sample', {
      method: 'POST', headers: { 'Content-Type': 'application/json' },
      body: JSON.stringify({ sample, question }),
    }).then(handle<DiagnoseResponse>),

  diagnoseUpload: (file: File, question: string) => {
    const fd = new FormData();
    fd.append('file', file);
    fd.append('question', question);
    return fetch('/api/diagnose/upload', { method: 'POST', body: fd }).then(handle<DiagnoseResponse>);
  },

  chat: (question: string, context: DiagnoseResponse) =>
    fetch('/api/chat', {
      method: 'POST', headers: { 'Content-Type': 'application/json' },
      body: JSON.stringify({ question, context }),
    }).then(handle<ChatResponse>),
};

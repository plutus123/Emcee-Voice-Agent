// GET /healthz (rewritten to /api/healthz): liveness for monitors. No configuration needed.

import { route } from './_lib.js';

export default route(['GET', 'HEAD'], () => ({ ok: true }));

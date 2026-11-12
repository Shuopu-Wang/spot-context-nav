(() => {
  const canvas = document.getElementById('canvas');
  const ctx = canvas.getContext('2d');
  const odomCanvas = document.getElementById('odomCanvas');
  const odomCtx = odomCanvas.getContext('2d');
  const logEl = document.getElementById('log');
  const projMeta = document.getElementById('projMeta');
  const odomMeta = document.getElementById('odomMeta');

  let mode = 'live'; // live | capture | depth
  let drawMode = 'click';
  let img = new Image();
  let projectedPointCount = -1; // points.length at last successful projection
  let points = []; // display-space points {x,y} relative to canvas CSS box... we store in canvas pixel coords
  let projectedPath = []; // image-space overlay from server optional
  let imagePixels = [];
  let captureId = '';
  let imageW = 0;
  let imageH = 0;
  let drawing = false;
  let status = {};
  let showDepthValid = false;
  let showFloorGrid = true; // metric floor grid on capture (intrinsics + cam height/TF)
  let depthReturnMode = 'live'; // mode to restore when toggling depth off
  let odomView = null;
  let focusOdom = false;
  let lastExecState = '';
  const EXEC_STATES = new Set(['following', 'waiting_deadman', 'stopping']);

  function log(msg) {
    const t = new Date().toLocaleTimeString();
    logEl.textContent = `[${t}] ${msg}\n` + logEl.textContent;
  }

  function setOdomFocus(on, reason) {
    const next = !!on;
    if (next === focusOdom) {
      if (next) {
        const vp = document.getElementById('odomViewport');
        if (vp) vp.scrollIntoView({ behavior: 'smooth', block: 'nearest' });
      }
      return;
    }
    focusOdom = next;
    const root = document.getElementById('viewports');
    const btn = document.getElementById('btnShowCamera');
    if (root) root.classList.toggle('focus-odom', focusOdom);
    if (btn) btn.hidden = !focusOdom;
    if (focusOdom) {
      const vp = document.getElementById('odomViewport');
      if (vp) vp.scrollIntoView({ behavior: 'smooth', block: 'nearest' });
      if (reason) log(reason);
      refreshOdomView();
    }
  }

  function fmt(n, digits = 2) {
    return (typeof n === 'number' && Number.isFinite(n)) ? n.toFixed(digits) : '—';
  }

  function deg(rad) {
    return (rad * 180) / Math.PI;
  }

  function setDot(id, ok, label) {
    const el = document.getElementById(id);
    el.textContent = label;
    el.className = ok === true ? 'ok' : ok === false ? 'bad' : 'warn';
  }

  // Re-render the frozen capture's floor grid while the external planner's
  // trajectory changes (throttled), plus once more when it goes inactive.
  let lastPlannerVersion = -1;
  let lastPlannerActive = false;
  let lastPlannerRefresh = 0;
  async function maybeRefreshPlannerOverlay(planner) {
    if (!planner || mode !== 'capture' || !showFloorGrid) return;
    const now = Date.now();
    const changed = planner.version !== lastPlannerVersion;
    const deactivated = lastPlannerActive && !planner.active;
    if ((planner.active && changed && now - lastPlannerRefresh > 1000) || deactivated) {
      lastPlannerVersion = planner.version;
      lastPlannerActive = planner.active;
      lastPlannerRefresh = now;
      try { await loadCaptureImage(); } catch (_) {}
    } else if (!planner.active) {
      lastPlannerActive = false;
    }
  }

  async function refreshStatus() {
    try {
      const r = await fetch('/api/status');
      status = await r.json();
      setDot('sCamera', status.camera_ready, `camera: ${status.camera_ready ? 'ok' : 'waiting'}`);
      setDot('sOdom', status.odom_ready, `odom: ${status.odom_ready ? 'ok' : 'waiting'}`);
      setDot('sTf', status.tf_ready, `tf: ${status.tf_ready ? 'ok' : 'missing'}`);
      const warnEl = document.getElementById('sWarn');
      if (warnEl) {
        const warns = Array.isArray(status.warnings) ? status.warnings : [];
        warnEl.hidden = warns.length === 0;
        warnEl.textContent = warns.length ? `⚠ ${warns.join(' | ')}` : '';
        warnEl.className = 'bad';
      }
      setDot('sCapture', status.capture_ready, `capture: ${status.capture_id || 'none'}`);
      setDot('sArmed', status.armed, `armed: ${status.armed}${status.allow_cmd_vel ? '' : ' (dry-run)'}`);
      if (status.deadman_required) {
        setDot(
          'sDeadman',
          status.deadman_held,
          `deadman: ${status.deadman_held ? 'HELD' : 'release'} (${status.deadman_hint || 'R1'})`
        );
      } else {
        setDot('sDeadman', null, 'deadman: off');
      }
      const stateOk = status.state === 'following';
      setDot('sState', stateOk ? true : (status.state === 'waiting_deadman' ? null : false), `state: ${status.state || '—'}`);
      const banner = document.getElementById('deadmanBanner');
      if (banner) {
        banner.innerHTML = status.deadman_hint
          ? `Live motion requires <strong>${status.deadman_hint}</strong>. Flip Spektrum out of AUTONOMOUS to stop. Manual mode still overrides.`
          : 'Live motion requires Spektrum <strong>D-switch in AUTONOMOUS</strong>.';
      }
      captureId = status.capture_id || captureId;
      maybeRefreshPlannerOverlay(status.planner);
      if (!status.projection || !status.projection.message) {
        projMeta.textContent = '';
      } else {
        projMeta.textContent =
          `projection: ${status.projection.message} | length=${(status.projection.length_m || 0).toFixed(2)} m`;
      }
      // Auto-switch to top-down when execution begins; stay until user shows camera / new capture.
      const st = status.state || '';
      if (EXEC_STATES.has(st) && !EXEC_STATES.has(lastExecState)) {
        setOdomFocus(true, 'Switched to top-down odom view (executing)');
      }
      lastExecState = st;
    } catch (e) {
      setDot('sCamera', false, 'camera: ui offline');
    }
  }

  async function heartbeat() {
    try { await fetch('/api/heartbeat', { method: 'POST' }); } catch (_) {}
  }

  function canvasDisplaySize() {
    const rect = canvas.getBoundingClientRect();
    return { width: rect.width, height: rect.height };
  }

  function eventToCanvasPixel(ev) {
    const rect = canvas.getBoundingClientRect();
    const scaleX = canvas.width / rect.width;
    const scaleY = canvas.height / rect.height;
    return {
      x: (ev.clientX - rect.left) * scaleX,
      y: (ev.clientY - rect.top) * scaleY,
      // Also keep display (CSS) coords for letterbox-aware server mapping against natural image
      dx: ev.clientX - rect.left,
      dy: ev.clientY - rect.top,
      dw: rect.width,
      dh: rect.height,
    };
  }

  function redraw() {
    ctx.fillStyle = '#000';
    ctx.fillRect(0, 0, canvas.width, canvas.height);
    if (img.complete && img.naturalWidth > 0) {
      // object-fit: contain equivalent
      const scale = Math.min(canvas.width / img.naturalWidth, canvas.height / img.naturalHeight);
      const dw = img.naturalWidth * scale;
      const dh = img.naturalHeight * scale;
      const ox = (canvas.width - dw) / 2;
      const oy = (canvas.height - dh) / 2;
      ctx.drawImage(img, ox, oy, dw, dh);
    }
    // path overlay in canvas pixels
    if (points.length) {
      ctx.strokeStyle = '#3d9cf0';
      ctx.fillStyle = '#e0a106';
      ctx.lineWidth = 2;
      ctx.beginPath();
      points.forEach((p, i) => {
        if (i === 0) ctx.moveTo(p.cx, p.cy);
        else ctx.lineTo(p.cx, p.cy);
      });
      ctx.stroke();
      points.forEach((p, i) => {
        ctx.beginPath();
        ctx.arc(p.cx, p.cy, 5, 0, Math.PI * 2);
        ctx.fill();
        ctx.fillStyle = '#fff';
        ctx.font = '12px sans-serif';
        ctx.fillText(String(i + 1), p.cx + 7, p.cy - 7);
        ctx.fillStyle = '#e0a106';
      });
    }
  }

  function loadImage(url) {
    return new Promise((resolve, reject) => {
      const next = new Image();
      next.onload = () => {
        img = next;
        // Keep internal canvas resolution matching image for crisp overlay if capture known
        if (mode === 'capture' && imageW && imageH) {
          canvas.width = imageW;
          canvas.height = imageH;
        } else if (next.naturalWidth) {
          canvas.width = next.naturalWidth;
          canvas.height = next.naturalHeight;
        }
        redraw();
        resolve();
      };
      next.onerror = reject;
      next.src = url + (url.includes('?') ? '&' : '?') + 't=' + Date.now();
    });
  }

  let liveBusy = false;
  async function tickLive() {
    if (mode === 'live') {
      // Never stack requests: a slow overlay frame would otherwise pile up
      // behind the SSH tunnel and starve the rest of the UI.
      if (liveBusy) return;
      liveBusy = true;
      try {
        // Floor grid toggle also applies to live: grid + planner trajectory.
        await loadImage(showFloorGrid ? '/api/live_grid.jpg' : '/api/live.jpg');
      } catch (_) {
      } finally {
        liveBusy = false;
      }
      return;
    }
    if (mode === 'depth' && depthReturnMode === 'live') {
      try { await loadImage('/api/depth_valid.jpg?source=live'); } catch (_) {}
    }
  }

  function depthValidUrl() {
    // Prefer frozen capture depth when available so overlay matches projection.
    if (captureId || depthReturnMode === 'capture') {
      return '/api/depth_valid.jpg?source=capture';
    }
    return '/api/depth_valid.jpg?source=live';
  }

  function captureImageUrl() {
    return showFloorGrid ? '/api/floor_grid.jpg' : '/api/capture.jpg';
  }

  function syncFloorGridButton() {
    const btn = document.getElementById('btnFloorGrid');
    if (!btn) return;
    btn.textContent = showFloorGrid ? 'Hide floor grid' : 'Show floor grid';
  }

  async function loadCaptureImage() {
    await loadImage(captureImageUrl());
  }

  async function setFloorGridVisible(on) {
    showFloorGrid = !!on;
    syncFloorGridButton();
    if (mode === 'capture' || (mode === 'depth' && depthReturnMode === 'capture')) {
      // If depth overlay is up, leave it; otherwise refresh capture with/without grid.
      if (mode === 'capture') {
        try {
          await loadCaptureImage();
          log(showFloorGrid
            ? 'Floor grid on (0.5 m cells via intrinsics + capture TF)'
            : 'Floor grid off');
        } catch (_) {
          log('Floor grid unavailable (need a capture)');
          showFloorGrid = false;
          syncFloorGridButton();
        }
      }
    }
  }

  async function setDepthValidVisible(on) {
    showDepthValid = on;
    const btn = document.getElementById('btnDepthValid');
    if (on) {
      if (mode !== 'depth') depthReturnMode = mode;
      mode = 'depth';
      btn.textContent = 'Hide valid depth';
      try {
        await loadImage(depthValidUrl());
        log('Valid depth overlay: green=usable, magenta=invalid');
      } catch (_) {
        log('Depth overlay unavailable (need camera or capture)');
        showDepthValid = false;
        mode = depthReturnMode;
        btn.textContent = 'Show valid depth';
      }
    } else {
      btn.textContent = 'Show valid depth';
      mode = depthReturnMode;
      if (mode === 'capture') {
        await loadCaptureImage();
      } else {
        mode = 'live';
        await tickLive();
      }
    }
  }

  document.querySelectorAll('input[name=mode]').forEach((el) => {
    el.addEventListener('change', () => { drawMode = el.value; });
  });

  canvas.addEventListener('pointerdown', (ev) => {
    if (mode === 'depth' && depthReturnMode === 'capture') {
      // Allow clicking while viewing capture depth overlay.
    } else if (mode !== 'capture') {
      log('Capture/freeze a frame before drawing');
      return;
    }
    const p = eventToCanvasPixel(ev);
    if (drawMode === 'click') {
      points.push({ cx: p.x, cy: p.y, dx: p.dx, dy: p.dy, dw: p.dw, dh: p.dh });
      redraw();
    } else {
      drawing = true;
      points.push({ cx: p.x, cy: p.y, dx: p.dx, dy: p.dy, dw: p.dw, dh: p.dh });
      canvas.setPointerCapture(ev.pointerId);
      redraw();
    }
  });

  canvas.addEventListener('pointermove', (ev) => {
    if (!drawing || mode !== 'capture') return;
    const p = eventToCanvasPixel(ev);
    const last = points[points.length - 1];
    if (!last || Math.hypot(p.x - last.cx, p.y - last.cy) > 8) {
      points.push({ cx: p.x, cy: p.y, dx: p.dx, dy: p.dy, dw: p.dw, dh: p.dh });
      redraw();
    }
  });

  canvas.addEventListener('pointerup', () => { drawing = false; });

  document.getElementById('btnLive').onclick = async () => {
    showDepthValid = false;
    document.getElementById('btnDepthValid').textContent = 'Show valid depth';
    mode = 'live';
    depthReturnMode = 'live';
    points = [];
    projectedPointCount = -1;
    log('Showing live camera');
    await tickLive();
  };

  document.getElementById('btnCapture').onclick = async () => {
    const r = await fetch('/api/capture', { method: 'POST' });
    const data = await r.json();
    log(data.message || JSON.stringify(data));
    if (!data.success) return;
    setOdomFocus(false); // need camera to draw the next path
    showDepthValid = false;
    document.getElementById('btnDepthValid').textContent = 'Show valid depth';
    mode = 'capture';
    depthReturnMode = 'capture';
    points = [];
    projectedPointCount = -1;
    imagePixels = [];
    captureId = data.capture_id;
    imageW = data.image_width;
    imageH = data.image_height;
    // Default: show metric floor grid on the frozen frame (prof calibration view).
    showFloorGrid = true;
    syncFloorGridButton();
    try {
      await loadCaptureImage();
      const fz = (typeof data.floor_z_m === 'number') ? data.floor_z_m.toFixed(2) : '?';
      log(`Capture ready with floor grid (floor_z=${fz} m) — ${data.message || ''}`);
    } catch (_) {
      showFloorGrid = false;
      syncFloorGridButton();
      await loadImage('/api/capture.jpg');
      log('Capture ready (floor grid failed; showing raw RGB)');
    }
  };

  document.getElementById('btnFloorGrid').onclick = async () => {
    if (mode !== 'capture' && !(mode === 'depth' && depthReturnMode === 'capture')) {
      log('Capture/freeze a frame first to show the floor grid');
      return;
    }
    // Leave depth overlay if active; toggle applies next time capture is shown.
    if (mode === 'depth') {
      showFloorGrid = !showFloorGrid;
      syncFloorGridButton();
      log(showFloorGrid
        ? 'Floor grid will show when you hide depth overlay'
        : 'Floor grid off');
      return;
    }
    await setFloorGridVisible(!showFloorGrid);
  };

  document.getElementById('btnDepthValid').onclick = async () => {
    await setDepthValidVisible(!showDepthValid);
  };

  document.getElementById('btnClear').onclick = () => {
    points = [];
    projectedPointCount = -1;
    imagePixels = [];
    projectedPath = [];
    redraw();
    log('Cleared drawn path');
  };

  document.getElementById('btnProject').onclick = async () => {
    if (!points.length) {
      log('No points to project');
      return;
    }
    // Send display coordinates relative to the canvas CSS box; server applies letterbox mapping
    // against the frozen image. Because we set canvas.width=imageW, CSS letterboxing of the
    // <canvas> element itself is handled here by converting canvas-pixel -> normalized display.
    // Simplest correct path: convert canvas pixels directly (canvas buffer == image pixels when captured).
    const pixels = points.map((p) => ({
      u: Math.round(p.cx),
      v: Math.round(p.cy),
    }));
    const body = {
      capture_id: captureId,
      pixels,
    };
    const r = await fetch('/api/project', {
      method: 'POST',
      headers: { 'Content-Type': 'application/json' },
      body: JSON.stringify(body),
    });
    const data = await r.json();
    log(data.message || JSON.stringify(data));
    if (data.point_statuses) {
      log('statuses: ' + data.point_statuses.join(', '));
    }
    imagePixels = data.image_pixels || pixels;
    projMeta.textContent =
      `accepted=${data.accepted_count} rejected=${data.rejected_count} length=${(data.length_m || 0).toFixed(2)} m`;
    if (data.path) {
      projectedPath = data.path;
    }
    projectedPointCount = data.success ? points.length : -1;
    // Refresh floor-grid image so the reprojected path appears on the camera view.
    if (data.success && mode === 'capture' && showFloorGrid) {
      try { await loadCaptureImage(); } catch (_) {}
    }
  };

  document.getElementById('btnArm').onclick = async () => {
    const r = await fetch('/api/arm', {
      method: 'POST',
      headers: { 'Content-Type': 'application/json' },
      body: JSON.stringify({ armed: true }),
    });
    const data = await r.json();
    log(data.message || JSON.stringify(data));
    refreshStatus();
  };

  document.getElementById('btnExecute').onclick = async () => {
    if (!points.length) {
      log('Execute: click waypoints on a captured frame first');
      return;
    }
    if (projectedPointCount !== points.length) {
      log('Execute: press "Project preview" first (path not projected for current waypoints)');
      return;
    }
    const r = await fetch('/api/execute', { method: 'POST' });
    const data = await r.json();
    log(data.message || JSON.stringify(data));
    if (data.success) {
      setOdomFocus(true, 'Switched to top-down odom view (executing)');
    }
    refreshStatus();
    refreshOdomView();
  };

  document.getElementById('btnStop').onclick = async () => {
    const r = await fetch('/api/stop', { method: 'POST' });
    const data = await r.json();
    log(data.message || JSON.stringify(data));
    refreshStatus();
  };

  document.getElementById('btnShowCamera').onclick = () => {
    setOdomFocus(false);
    log('Showing camera view again');
  };

  document.getElementById('btnClearTrail').onclick = async () => {
    try {
      await fetch('/api/odom_trail/clear', { method: 'POST' });
      log('Cleared odom trail');
      refreshOdomView();
    } catch (_) {
      log('Failed to clear trail');
    }
  };

  // Fixed scale (no auto-zoom). Always show a square window of this half-size in meters.
  const ODOM_HALF_M = 5.0;

  function computeBounds(view) {
    // Anchor on capture pose (stable for a run), else path start, else live robot.
    let cx = 0;
    let cy = 0;
    if (view.capture_pose) {
      cx = view.capture_pose.x;
      cy = view.capture_pose.y;
    } else if (view.path && view.path.length) {
      cx = view.path[0].x;
      cy = view.path[0].y;
    } else if (view.robot) {
      cx = view.robot.x;
      cy = view.robot.y;
    }
    const half = ODOM_HALF_M;
    return { minX: cx - half, maxX: cx + half, minY: cy - half, maxY: cy + half };
  }

  function worldToCanvas(x, y, bounds) {
    const w = odomCanvas.width;
    const h = odomCanvas.height;
    const sx = w / (bounds.maxX - bounds.minX);
    const sy = h / (bounds.maxY - bounds.minY);
    // Y-up in odom -> Y-down on canvas
    return {
      x: (x - bounds.minX) * sx,
      y: (bounds.maxY - y) * sy,
      scale: Math.min(sx, sy),
    };
  }

  function drawRobot(pose, bounds, color, sizePx) {
    if (!pose) return;
    const p = worldToCanvas(pose.x, pose.y, bounds);
    const len = sizePx;
    const yaw = pose.yaw || 0;
    // Canvas Y is flipped; rotate heading accordingly.
    const tipX = p.x + Math.cos(yaw) * len;
    const tipY = p.y - Math.sin(yaw) * len;
    const leftX = p.x + Math.cos(yaw + 2.5) * len * 0.65;
    const leftY = p.y - Math.sin(yaw + 2.5) * len * 0.65;
    const rightX = p.x + Math.cos(yaw - 2.5) * len * 0.65;
    const rightY = p.y - Math.sin(yaw - 2.5) * len * 0.65;
    odomCtx.beginPath();
    odomCtx.moveTo(tipX, tipY);
    odomCtx.lineTo(leftX, leftY);
    odomCtx.lineTo(rightX, rightY);
    odomCtx.closePath();
    odomCtx.fillStyle = color;
    odomCtx.fill();
    odomCtx.strokeStyle = '#0b0d10';
    odomCtx.lineWidth = 1;
    odomCtx.stroke();
  }

  function drawOdomView(view) {
    const w = odomCanvas.width;
    const h = odomCanvas.height;
    odomCtx.fillStyle = '#0a1018';
    odomCtx.fillRect(0, 0, w, h);

    if (!view || (!view.robot && !(view.path && view.path.length))) {
      odomCtx.fillStyle = '#6b7a8a';
      odomCtx.font = '14px sans-serif';
      odomCtx.fillText('Waiting for odometry / projected path…', 16, 28);
      return;
    }

    const bounds = computeBounds(view);
    const span = bounds.maxX - bounds.minX;

    // Meter grid (fixed scale → 1 m cells)
    const step = 1.0;
    odomCtx.strokeStyle = '#1a2736';
    odomCtx.lineWidth = 1;
    const x0 = Math.floor(bounds.minX / step) * step;
    const y0 = Math.floor(bounds.minY / step) * step;
    for (let x = x0; x <= bounds.maxX + 1e-9; x += step) {
      const a = worldToCanvas(x, bounds.minY, bounds);
      const b = worldToCanvas(x, bounds.maxY, bounds);
      odomCtx.beginPath();
      odomCtx.moveTo(a.x, a.y);
      odomCtx.lineTo(b.x, b.y);
      odomCtx.stroke();
    }
    for (let y = y0; y <= bounds.maxY + 1e-9; y += step) {
      const a = worldToCanvas(bounds.minX, y, bounds);
      const b = worldToCanvas(bounds.maxX, y, bounds);
      odomCtx.beginPath();
      odomCtx.moveTo(a.x, a.y);
      odomCtx.lineTo(b.x, b.y);
      odomCtx.stroke();
    }

    // Driven trail
    if (view.trail && view.trail.length > 1) {
      odomCtx.strokeStyle = '#3cbf7a';
      odomCtx.lineWidth = 2;
      odomCtx.beginPath();
      view.trail.forEach((p, i) => {
        const c = worldToCanvas(p.x, p.y, bounds);
        if (i === 0) odomCtx.moveTo(c.x, c.y);
        else odomCtx.lineTo(c.x, c.y);
      });
      odomCtx.stroke();
    }

    // Planned path
    if (view.path && view.path.length) {
      odomCtx.strokeStyle = '#3d9cf0';
      odomCtx.lineWidth = 2.5;
      odomCtx.beginPath();
      view.path.forEach((p, i) => {
        const c = worldToCanvas(p.x, p.y, bounds);
        if (i === 0) odomCtx.moveTo(c.x, c.y);
        else odomCtx.lineTo(c.x, c.y);
      });
      odomCtx.stroke();
      view.path.forEach((p, i) => {
        const c = worldToCanvas(p.x, p.y, bounds);
        odomCtx.beginPath();
        odomCtx.arc(c.x, c.y, i === 0 ? 4 : 3, 0, Math.PI * 2);
        odomCtx.fillStyle = i === 0 ? '#9ec9f5' : '#3d9cf0';
        odomCtx.fill();
      });
    }

    // Active waypoint
    if (view.active_waypoint) {
      const c = worldToCanvas(view.active_waypoint.x, view.active_waypoint.y, bounds);
      odomCtx.strokeStyle = '#e0a106';
      odomCtx.lineWidth = 2;
      odomCtx.beginPath();
      odomCtx.arc(c.x, c.y, 8, 0, Math.PI * 2);
      odomCtx.stroke();
    }

    // Goal + tolerance circle
    if (view.goal) {
      const c = worldToCanvas(view.goal.x, view.goal.y, bounds);
      const tol = view.goal_tolerance_m || 0.15;
      const rPx = Math.max(4, tol * (w / span));
      odomCtx.strokeStyle = 'rgba(224, 161, 6, 0.85)';
      odomCtx.fillStyle = 'rgba(224, 161, 6, 0.12)';
      odomCtx.lineWidth = 2;
      odomCtx.beginPath();
      odomCtx.arc(c.x, c.y, rPx, 0, Math.PI * 2);
      odomCtx.fill();
      odomCtx.stroke();
      // Crosshair
      odomCtx.beginPath();
      odomCtx.moveTo(c.x - 10, c.y);
      odomCtx.lineTo(c.x + 10, c.y);
      odomCtx.moveTo(c.x, c.y - 10);
      odomCtx.lineTo(c.x, c.y + 10);
      odomCtx.stroke();
    }

    // Error line robot -> goal
    if (view.robot && view.goal) {
      const a = worldToCanvas(view.robot.x, view.robot.y, bounds);
      const b = worldToCanvas(view.goal.x, view.goal.y, bounds);
      odomCtx.strokeStyle = 'rgba(224, 85, 85, 0.7)';
      odomCtx.setLineDash([5, 4]);
      odomCtx.lineWidth = 1.5;
      odomCtx.beginPath();
      odomCtx.moveTo(a.x, a.y);
      odomCtx.lineTo(b.x, b.y);
      odomCtx.stroke();
      odomCtx.setLineDash([]);
    }

    drawRobot(view.capture_pose, bounds, '#6b7a8a', 14);
    drawRobot(view.robot, bounds, '#5ee0ff', 18);

    // Scale bar (1 m at fixed zoom)
    const barM = 1;
    const barPx = barM * (w / span);
    odomCtx.fillStyle = '#c5d0db';
    odomCtx.fillRect(14, h - 22, barPx, 3);
    odomCtx.font = '11px sans-serif';
    odomCtx.fillText(`${barM} m`, 14, h - 28);
    odomCtx.fillText('+x right  +y up', w - 110, h - 14);
  }

  function updateOdomMeta(view) {
    const frameEl = document.getElementById('odomFrame');
    if (frameEl) frameEl.textContent = (view && view.frame_id) || 'odom';
    if (!view) {
      odomMeta.textContent = 'Waiting for odometry…';
      return;
    }
    const parts = [];
    if (view.robot) {
      parts.push(
        `robot  x=${fmt(view.robot.x)}  y=${fmt(view.robot.y)}  yaw=${fmt(deg(view.robot.yaw), 1)}°`
      );
    } else {
      parts.push('robot  (no odom yet)');
    }
    if (view.goal) {
      parts.push(`goal   x=${fmt(view.goal.x)}  y=${fmt(view.goal.y)}`);
    } else {
      parts.push('goal   (project a path)');
    }
    if (view.error) {
      const e = view.error;
      const cls = e.inside_tolerance ? 'ok' : 'bad';
      parts.push(
        `<span class="${cls}">error  dist=${fmt(e.dist_m)} m  fwd=${fmt(e.forward_m)}  ` +
        `left=${fmt(e.left_m)}  tol=${fmt(view.goal_tolerance_m)} m  ` +
        `[${e.inside_tolerance ? 'INSIDE' : 'OUTSIDE'}]</span>`
      );
    }
    if (view.start_offset) {
      const s = view.start_offset;
      parts.push(
        `<span class="warn">path[0]−capture_pose  dist=${fmt(s.dist_m)} m  ` +
        `dx=${fmt(s.dx_m)}  dy=${fmt(s.dy_m)}</span>`
      );
    }
    if (view.waypoint_count) {
      parts.push(`wp ${view.waypoint_index + 1}/${view.waypoint_count}  state=${view.state || '—'}`);
    }
    odomMeta.innerHTML = parts.join('\n');
  }

  async function refreshOdomView() {
    try {
      const r = await fetch('/api/odom_view');
      odomView = await r.json();
      drawOdomView(odomView);
      updateOdomMeta(odomView);
    } catch (_) {
      odomMeta.textContent = 'odom view offline';
    }
  }

  // When the tab is hidden/closed, heartbeats stop -> follower disarms if UI-executing.
  window.addEventListener('beforeunload', () => {
    navigator.sendBeacon('/api/stop');
  });

  setInterval(refreshStatus, 500);
  setInterval(heartbeat, 400);
  setInterval(tickLive, 400);
  setInterval(refreshOdomView, 200);
  refreshStatus();
  refreshOdomView();
  tickLive();
  log('UI ready. Default robot launch is dry-run/disarmed. Top-down odom view enabled.');
})();

// Hand-authored teaching examples. No model, contest file or network request is used.
const cases = [
  { id: 'A', cat: .82, lgb: .50, late: true },
  { id: 'B', cat: .71, lgb: .62, late: false },
  { id: 'C', cat: .62, lgb: .85, late: true },
  { id: 'D', cat: .84, lgb: .47, late: false },
  { id: 'E', cat: .54, lgb: .77, late: true },
  { id: 'F', cat: .58, lgb: .58, late: false },
  { id: 'G', cat: .42, lgb: .52, late: false },
  { id: 'H', cat: .86, lgb: .72, late: true },
  { id: 'I', cat: .29, lgb: .40, late: false },
  { id: 'J', cat: .36, lgb: .35, late: false }
];
const byId = id => document.getElementById(id);
const roundScore = value => Math.round(value * 1e12) / 1e12;

function normalizedRanks(values) {
  const ranks = values.map(value => {
    const below = values.filter(other => other < value).length;
    const equal = values.filter(other => other === value).length;
    return below + (equal - 1) / 2;
  });
  const min = Math.min(...ranks);
  const span = Math.max(...ranks) - min;
  return ranks.map(rank => span ? (rank - min) / span : 0);
}

function blend(data, weight, mode) {
  const cats = data.map(row => row.cat);
  const lgbs = data.map(row => row.lgb);
  const left = mode === 'rank' ? normalizedRanks(cats) : cats;
  const right = mode === 'rank' ? normalizedRanks(lgbs) : lgbs;
  return data.map((row, i) => ({
    ...row, left: left[i], right: right[i],
    score: roundScore(weight * left[i] + (1 - weight) * right[i])
  })).sort((a, b) => b.score - a.score || a.id.localeCompare(b.id));
}

function rocCurve(sorted) {
  const positives = sorted.filter(row => row.late).length;
  const negatives = sorted.length - positives;
  const points = [[0, 0]];
  const thresholds = [null];
  let tp = 0, fp = 0, auc = 0;
  for (let i = 0; i < sorted.length; i++) {
    if (sorted[i].late) tp++;
    else fp++;
    if (sorted[i + 1]?.score === sorted[i].score) continue;
    const previous = points[points.length - 1];
    const point = [fp / negatives, tp / positives];
    auc += (point[0] - previous[0]) * (point[1] + previous[1]) / 2;
    points.push(point);
    thresholds.push(sorted[i].score);
  }
  return { points, thresholds, positives, negatives, auc, pairs: positives * negatives };
}

const reducedMotion = matchMedia('(prefers-reduced-motion: reduce)');
const trace = { steps: [], distance: 0, index: 0, frame: 0, timer: 0 };
const curveLine = byId('roc-curve');
const ranking = byId('ranking');
let lastRanked = [];
let expanded = false;

function showPlayState() {
  byId('trace-play').classList.toggle('is-playing', Boolean(trace.timer));
  byId('trace-action').textContent = reducedMotion.matches ? 'ดูจุดถัดไป' : trace.timer ? 'พักการไล่จุด' : 'ไล่จุดบนกราฟ';
}

function pauseTrace() {
  clearInterval(trace.timer);
  trace.timer = 0;
  showPlayState();
}

function paintDistance(distance) {
  trace.distance = distance;
  const point = curveLine.getPointAtLength(distance);
  const totalDistance = trace.steps[trace.steps.length - 1].distance;
  curveLine.style.strokeDashoffset = String(1 - distance / totalDistance);
  byId('roc-point').setAttribute('cx', point.x);
  byId('roc-point').setAttribute('cy', point.y);
}

function setStep(index, duration = 240) {
  cancelAnimationFrame(trace.frame);
  trace.index = index;
  const step = trace.steps[index];
  const cutoff = index ? 'เกณฑ์ ≈ ' + step.threshold.toFixed(3) : 'ก่อนแจ้งเตือนเคสแรก';
  byId('trace-count').textContent = cutoff;
  byId('trace-note').textContent = step.note;
  byId('trace-step').value = String(index);
  byId('trace-step').setAttribute('aria-valuetext', cutoff + ' · ' + step.note);
  const start = trace.distance;
  if (reducedMotion.matches || !duration || start === step.distance) {
    paintDistance(step.distance);
    return;
  }
  const started = performance.now();
  function advance(now) {
    const progress = Math.min((now - started) / duration, 1);
    const ease = 1 - (1 - progress) ** 3;
    paintDistance(start + (step.distance - start) * ease);
    if (progress < 1) trace.frame = requestAnimationFrame(advance);
  }
  trace.frame = requestAnimationFrame(advance);
}

function updateTrace({ points, thresholds, positives, negatives }) {
  pauseTrace();
  const priorPath = curveLine.getAttribute('d');
  const coords = points.map(([fpr, tpr]) => [fpr * 386, (1 - tpr) * 172]);
  const path = coords.map(([x, y], i) => (i ? 'L' : 'M') + x + ' ' + y).join(' ');
  trace.steps = [];
  let distance = 0;
  for (const [i, [x, y]] of coords.entries()) {
    if (i) distance += Math.hypot(x - coords[i - 1][0], y - coords[i - 1][1]);
    const [fpr, tpr] = points[i];
    const note = 'ตรวจพบเคสค้างชำระ ' + Math.round(tpr * positives) + '/' + positives
      + ' · แจ้งเตือนเคสปกติ ' + Math.round(fpr * negatives) + '/' + negatives;
    trace.steps.push({ distance, threshold: thresholds[i], note });
  }
  const previous = byId('roc-previous');
  if (priorPath && path !== priorPath && !reducedMotion.matches) {
    previous.getAnimations().forEach(animation => animation.cancel());
    previous.setAttribute('d', priorPath);
    previous.animate([{ opacity: .4 }, { opacity: 0 }], { duration: 380, easing: 'ease-out' });
  }
  curveLine.setAttribute('d', path);
  byId('roc-track').setAttribute('d', path);
  byId('roc-area').setAttribute('d', path + ' L386 172 Z');
  byId('trace-step').max = String(trace.steps.length - 1);
  setStep(trace.steps.length - 1, priorPath ? 0 : 850);
}

byId('trace-step').addEventListener('input', event => {
  pauseTrace();
  setStep(Number(event.target.value));
});
byId('trace-play').addEventListener('click', () => {
  if (trace.timer) return pauseTrace();
  const last = trace.steps.length - 1;
  if (reducedMotion.matches) return setStep((trace.index + 1) % trace.steps.length, 0);
  if (trace.index === last) setStep(0, 0);
  trace.timer = setInterval(() => {
    setStep(trace.index + 1, 320);
    if (trace.index === last) pauseTrace();
  }, 510);
  showPlayState();
});

function createRow(row) {
  const el = document.createElement('tr');
  el.dataset.case = row.id;
  el.innerHTML = '<th scope="row"><span class="case-rank"></span> <span class="case-id"></span></th>'
    + '<td><div class="score"><span class="bar" aria-hidden="true"><i></i></span><span class="value"></span></div></td>'
    + '<td><span class="outcome"></span></td>';
  el.querySelector('.case-id').textContent = row.id;
  const outcome = el.querySelector('.outcome');
  outcome.classList.toggle('late', row.late);
  outcome.textContent = row.late ? 'ค้างชำระ' : 'ปกติ';
  return el;
}

const rowsById = new Map(cases.map(row => [row.id, createRow(row)]));
function renderRanking() {
  const before = new Map(Array.from(ranking.rows, el => [el, el.getBoundingClientRect().top]));
  for (const el of ranking.rows) el.getAnimations().forEach(animation => animation.cancel());
  const visible = expanded ? lastRanked : lastRanked.slice(0, 5);
  const ordered = visible.map(row => rowsById.get(row.id));
  for (const el of Array.from(ranking.rows)) {
    if (!ordered.includes(el)) el.remove();
  }
  ordered.forEach((el, i) => {
    if (ranking.rows[i] !== el) ranking.insertBefore(el, ranking.rows[i] ?? null);
    el.querySelector('.case-rank').textContent = String(i + 1).padStart(2, '0');
    el.querySelector('.value').textContent = visible[i].score.toFixed(3);
    el.querySelector('.bar i').style.transform = 'scaleX(' + visible[i].score + ')';
  });
  if (!reducedMotion.matches && before.size) {
    for (const el of ordered) {
      const offset = before.has(el) ? before.get(el) - el.getBoundingClientRect().top : 0;
      if (Math.abs(offset) > 1) {
        el.animate([{ transform: 'translateY(' + offset + 'px)' }, { transform: 'none' }],
          { duration: 340, easing: 'cubic-bezier(.22,.75,.27,1)' });
      } else if (!before.has(el)) {
        el.animate([{ opacity: 0 }, { opacity: 1 }], { duration: 280 });
      }
    }
  }
  byId('expand').setAttribute('aria-expanded', String(expanded));
  byId('expand').textContent = expanded ? 'แสดงเฉพาะ 5 เคสแรก' : 'ดูให้ครบ 10 เคส';
}

function render() {
  const percent = Number(byId('weight').value);
  const weight = percent / 100;
  const mode = document.querySelector('input[name="space"]:checked').value;
  const ranked = blend(cases, weight, mode);
  const curve = rocCurve(ranked);
  const { auc, pairs } = curve;
  lastRanked = ranked;
  document.querySelector('.switch').classList.toggle('is-rank', mode === 'rank');
  const score = auc.toFixed(3);
  byId('cb-percent').textContent = percent + '%';
  byId('lgb-percent').textContent = (100 - percent) + '%';
  byId('weight').setAttribute('aria-valuetext', 'CatBoost ' + percent + '% และ LightGBM ' + (100 - percent) + '%');
  byId('lab-auc').textContent = 'AUC ' + score;
  byId('chart-auc').textContent = score;
  byId('roc-desc').textContent = 'กราฟ ROC ของเคสสมมติ มีพื้นที่ใต้กราฟ ' + score + ' เมื่อให้น้ำหนัก CatBoost ' + percent + '%';
  updateTrace(curve);
  const example = ranked.find(row => row.id === 'A');
  const isRank = mode === 'rank';
  byId('formula-label').textContent = isRank ? 'เคส A · อันดับ 0–1 ของ CatBoost และ LightGBM ตามลำดับ' : 'เคส A · คะแนนของ CatBoost และ LightGBM ตามลำดับ';
  byId('formula').textContent = example.left.toFixed(3) + ' × ' + weight.toFixed(2) + ' + ' + example.right.toFixed(3) + ' × ' + (1 - weight).toFixed(2) + ' ≈ ' + example.score.toFixed(3);
  byId('pair-note').textContent = 'จัดลำดับได้ ' + Number((auc * pairs).toFixed(1)) + ' จาก ' + pairs + ' คู่ เมื่อนับคู่ที่เสมอเป็นครึ่งคะแนน';
  renderRanking();
}
byId('weight').addEventListener('input', render);
document.querySelectorAll('input[name="space"]').forEach(radio => radio.addEventListener('change', render));
byId('expand').addEventListener('click', () => { expanded = !expanded; renderRanking(); });
reducedMotion.addEventListener('change', () => {
  pauseTrace();
  setStep(trace.index, 0);
  if (reducedMotion.matches) document.getAnimations().forEach(animation => animation.cancel());
});
document.addEventListener('visibilitychange', () => {
  if (document.hidden) pauseTrace();
});
if ('IntersectionObserver' in window) {
  const observer = new IntersectionObserver(entries => {
    for (const entry of entries) {
      if (!entry.isIntersecting) continue;
      entry.target.classList.add('is-revealed');
      observer.unobserve(entry.target);
    }
  }, { threshold: .12 });
  document.querySelectorAll('.lab-layout > .panel, .method article').forEach(el => observer.observe(el));
}
if (location.protocol === 'file:') byId('download').href = location.href.split('#')[0];
render();

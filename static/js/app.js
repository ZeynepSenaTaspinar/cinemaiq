/**
 * CinemaIQ — frontend JS
 *
 * Handles:
 * - Live movie search with debounced API calls
 * - "Rate & Discover" panel — add/remove/rate films
 * - Personalised recommendation fetch + render
 */

'use strict';

/* ── Utilities ──────────────────────────────────────────── */

const debounce = (fn, delay) => {
  let timer;
  return (...args) => {
    clearTimeout(timer);
    timer = setTimeout(() => fn(...args), delay);
  };
};

const el = id => document.getElementById(id);

/** Build a movie-card element from an API movie object (no links). */
function buildCard(movie, clickable = true) {
  const genres = (movie.genres || []).slice(0, 3);
  const year   = movie.year || '—';
  const rating = movie.weighted_rating ? movie.weighted_rating.toFixed(1) : '—';
  const count  = movie.rating_count  ? movie.rating_count.toLocaleString() : '—';

  const a = document.createElement(clickable ? 'a' : 'div');
  if (clickable) a.href = `/movie/${movie.movie_id}`;
  a.className = 'movie-card';
  a.dataset.id = movie.movie_id;

  a.innerHTML = `
    <div class="card-poster">
      <span class="card-year">${year}</span>
      <div class="card-genre-bg">${genres[0] || 'Film'}</div>
    </div>
    <div class="card-body">
      <h3 class="card-title">${escHtml(movie.title)}</h3>
      <div class="card-meta">
        <span class="card-rating">
          <svg viewBox="0 0 16 16" fill="currentColor" width="12" height="12">
            <path d="M8 1l2.1 4.3 4.7.7-3.4 3.3.8 4.7L8 11.5l-4.2 2.5.8-4.7L1.2 6l4.7-.7z"/>
          </svg>
          ${rating}
        </span>
        <span class="card-count">${count} ratings</span>
      </div>
      <div class="card-genres">
        ${genres.map(g => `<span class="tag">${escHtml(g)}</span>`).join('')}
      </div>
    </div>`;
  return a;
}

function escHtml(str) {
  return String(str)
    .replace(/&/g, '&amp;')
    .replace(/</g, '&lt;')
    .replace(/>/g, '&gt;')
    .replace(/"/g, '&quot;');
}

/* ── Hero search ────────────────────────────────────────── */

const heroInput   = el('searchInput');
const heroResults = el('searchResults');

if (heroInput) {
  const fetchResults = debounce(async query => {
    if (query.length < 2) { heroResults.hidden = true; return; }
    try {
      const res  = await fetch(`/api/search?q=${encodeURIComponent(query)}&limit=8`);
      const data = await res.json();
      renderHeroResults(data.results || []);
    } catch (_) { heroResults.hidden = true; }
  }, 260);

  heroInput.addEventListener('input', e => fetchResults(e.target.value.trim()));

  heroInput.addEventListener('keydown', e => {
    if (e.key === 'Escape') { heroResults.hidden = true; heroInput.blur(); }
  });

  document.addEventListener('click', e => {
    if (!el('searchWrap').contains(e.target)) heroResults.hidden = true;
  });
}

function renderHeroResults(movies) {
  heroResults.innerHTML = '';
  if (!movies.length) { heroResults.hidden = true; return; }
  movies.forEach(m => {
    const li = document.createElement('li');
    li.className = 'search-result-item';
    li.innerHTML = `
      <span class="sri-title">${escHtml(m.title)}</span>
      <span class="sri-meta">
        <span class="sri-year">${m.year || '—'}</span> &nbsp;·&nbsp;
        ${(m.genres || []).slice(0,2).join(', ')}
      </span>`;
    li.addEventListener('click', () => {
      window.location.href = `/movie/${m.movie_id}`;
    });
    heroResults.appendChild(li);
  });
  heroResults.hidden = false;
}

/* ── Rate & Discover ────────────────────────────────────── */

const rateInput   = el('rateSearchInput');
const rateResults = el('rateResults');
const ratedList   = el('ratedList');
const rateEmpty   = el('rateEmpty');
const getRecsBtn  = el('getRecsBtn');
const recsOutput  = el('recsOutput');
const recsGrid    = el('recsGrid');

/** Map: movieId → { movie, rating } */
const ratedMovies = new Map();

if (rateInput) {
  const fetchRate = debounce(async query => {
    if (query.length < 2) { rateResults.hidden = true; return; }
    try {
      const res  = await fetch(`/api/search?q=${encodeURIComponent(query)}&limit=6`);
      const data = await res.json();
      renderRateResults(data.results || []);
    } catch (_) { rateResults.hidden = true; }
  }, 260);

  rateInput.addEventListener('input', e => fetchRate(e.target.value.trim()));

  document.addEventListener('click', e => {
    if (!rateInput.parentElement.contains(e.target)) rateResults.hidden = true;
  });
}

function renderRateResults(movies) {
  rateResults.innerHTML = '';
  if (!movies.length) { rateResults.hidden = true; return; }
  movies.forEach(m => {
    if (ratedMovies.has(m.movie_id)) return; // already rated
    const li = document.createElement('li');
    li.className = 'search-result-item';
    li.innerHTML = `
      <span class="sri-title">${escHtml(m.title)}</span>
      <span class="sri-meta sri-year">${m.year || '—'}</span>`;
    li.addEventListener('click', () => {
      addRatedMovie(m);
      rateResults.hidden = true;
      rateInput.value = '';
    });
    rateResults.appendChild(li);
  });
  rateResults.hidden = false;
}

function addRatedMovie(movie) {
  if (ratedMovies.has(movie.movie_id)) return;
  ratedMovies.set(movie.movie_id, { movie, rating: 3.5 });
  renderRatedList();
  updateRecsButton();
}

function removeRatedMovie(id) {
  ratedMovies.delete(id);
  renderRatedList();
  updateRecsButton();
}

function setMovieRating(id, rating) {
  if (!ratedMovies.has(id)) return;
  ratedMovies.get(id).rating = rating;
  // Re-render stars
  const item = ratedList.querySelector(`[data-rated-id="${id}"]`);
  if (item) updateStars(item.querySelectorAll('.star-btn'), rating);
}

function updateStars(btns, rating) {
  btns.forEach((btn, i) => {
    const val = (i + 1) * 0.5; // stars: 0.5, 1, 1.5 … 5
    // Use half-star logic: full star thresholds at 1,2,3,4,5
    btn.classList.toggle('active', val <= rating);
  });
}

function renderRatedList() {
  // Keep existing DOM nodes alive for animation; rebuild is fine for small list
  const existing = ratedList.querySelectorAll('.rated-item');
  existing.forEach(n => n.remove());

  if (ratedMovies.size === 0) {
    rateEmpty.style.display = '';
    return;
  }
  rateEmpty.style.display = 'none';

  ratedMovies.forEach(({ movie, rating }, id) => {
    const div = document.createElement('div');
    div.className = 'rated-item';
    div.dataset.ratedId = id;

    // Build 10 half-star buttons (½ increments = 10 buttons for 0.5–5.0)
    const starsHtml = Array.from({ length: 10 }, (_, i) => {
      const val     = ((i + 1) * 0.5);
      const isHalf  = (i % 2 === 0);  // odd index = half star
      const symbol  = isHalf ? '½' : '★';
      const active  = val <= rating ? 'active' : '';
      return `<button class="star-btn ${active}" data-val="${val}" title="${val} stars">${symbol}</button>`;
    }).join('');

    div.innerHTML = `
      <span class="rated-title">${escHtml(movie.title)}</span>
      <span class="rated-year">${movie.year || ''}</span>
      <div class="star-picker">${starsHtml}</div>
      <button class="remove-btn" title="Remove">✕</button>`;

    div.querySelectorAll('.star-btn').forEach(btn => {
      btn.addEventListener('click', () => {
        const val = parseFloat(btn.dataset.val);
        setMovieRating(id, val);
      });
    });
    div.querySelector('.remove-btn').addEventListener('click', () => removeRatedMovie(id));

    ratedList.appendChild(div);
  });
}

function updateRecsButton() {
  if (getRecsBtn) getRecsBtn.disabled = ratedMovies.size === 0;
}

if (getRecsBtn) {
  getRecsBtn.addEventListener('click', fetchPersonalisedRecs);
}

async function fetchPersonalisedRecs() {
  if (ratedMovies.size === 0) return;

  getRecsBtn.disabled = true;
  getRecsBtn.innerHTML = `<div class="spinner"></div> Calculating…`;
  recsOutput.hidden = true;
  recsGrid.innerHTML = '';

  const payload = {
    n: 10,
    ratings: [...ratedMovies.values()].map(({ movie, rating }) => ({
      movie_id: movie.movie_id,
      rating,
    })),
  };

  try {
    const res  = await fetch('/api/recommend/user', {
      method:  'POST',
      headers: { 'Content-Type': 'application/json' },
      body:    JSON.stringify(payload),
    });
    const data = await res.json();

    if (data.recommendations && data.recommendations.length) {
      data.recommendations.forEach(m => recsGrid.appendChild(buildCard(m)));
      recsOutput.hidden = false;
      recsOutput.scrollIntoView({ behavior: 'smooth', block: 'start' });
    } else {
      recsGrid.innerHTML = '<p style="color:var(--text-muted)">No recommendations found. Try rating more films.</p>';
      recsOutput.hidden = false;
    }
  } catch (_) {
    recsGrid.innerHTML = '<p style="color:var(--text-muted)">Something went wrong. Is the server running?</p>';
    recsOutput.hidden = false;
  } finally {
    getRecsBtn.disabled = false;
    getRecsBtn.innerHTML = `
      <svg viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="2" width="18" height="18">
        <path d="M12 2L2 7l10 5 10-5-10-5zM2 17l10 5 10-5M2 12l10 5 10-5"/>
      </svg>
      Get My Recommendations`;
  }
}

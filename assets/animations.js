(function () {
  'use strict';

  var countedUp = false;

  function easeOutCubic(t) { return 1 - Math.pow(1 - t, 3); }

  function runCountUp(el) {
    var target = parseInt(el.getAttribute('data-target'), 10);
    var suffix = el.getAttribute('data-suffix') || '';
    var duration = 1800;
    var startTime = null;

    function step(ts) {
      if (!startTime) startTime = ts;
      var progress = Math.min((ts - startTime) / duration, 1);
      el.textContent = Math.round(easeOutCubic(progress) * target) + suffix;
      if (progress < 1) requestAnimationFrame(step);
    }
    requestAnimationFrame(step);
  }

  function initCountUps() {
    if (countedUp) return;
    var els = document.querySelectorAll('[data-count-up]');
    if (!els.length) return;
    countedUp = true;
    els.forEach(function (el) { runCountUp(el); });
  }

  // Hero video crossfade
  function initVideoCrossfade() {
    var videos = document.querySelectorAll('.hero-video-layer');
    if (videos.length < 2 || window._crossfadeInit) return;
    window._crossfadeInit = true;

    var current = 0;
    videos[current].classList.add('active');

    setInterval(function () {
      var next = (current + 1) % videos.length;
      videos[next].classList.add('active');
      var outgoing = current;
      setTimeout(function () {
        videos[outgoing].classList.remove('active');
      }, 1800);
      current = next;
    }, 9000); // switch every 9 seconds
  }

  // Scroll fade-in
  function checkFadeIns() {
    document.querySelectorAll('.fade-in-section:not(.visible)').forEach(function (el) {
      if (el.getBoundingClientRect().top < window.innerHeight * 0.9) {
        el.classList.add('visible');
      }
    });
  }

  window.addEventListener('scroll', checkFadeIns, { passive: true });

  // Watch for Dash hydration
  var observer = new MutationObserver(function () {
    initCountUps();
    checkFadeIns();
    initVideoCrossfade();
  });
  observer.observe(document.documentElement, { childList: true, subtree: true });

  // Also try on load
  window.addEventListener('load', function () {
    setTimeout(function () { initCountUps(); checkFadeIns(); }, 200);
  });
})();

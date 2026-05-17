// Main JS — navbar toggle, algo card colors
document.addEventListener('DOMContentLoaded', () => {
  // Navbar toggle
  const toggle = document.getElementById('navToggle');
  const navLinks = document.querySelector('.nav-links');
  if (toggle && navLinks) {
    toggle.addEventListener('click', () => navLinks.classList.toggle('open'));
  }

  // Set algo card CSS color variable
  document.querySelectorAll('.algo-card').forEach(card => {
    const color = card.getAttribute('data-color');
    if (color) card.style.setProperty('--c', color);
  });
});

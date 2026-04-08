// Simple client-side checks
document.addEventListener('DOMContentLoaded', () => {
  const form = document.getElementById('predictForm');
  if (!form) return;
  form.addEventListener('submit', (e) => {
    const nums = ['Temperature','Humidity','Moisture','Nitrogen','Potassium','Phosphorous'];
    for (const n of nums) {
      const el = form.querySelector(`[name="${n}"]`);
      if (!el || el.value.trim() === '' || isNaN(parseFloat(el.value))) {
        alert('Please enter valid numeric values for all fields.');
        e.preventDefault();
        return false;
      }
    }
  });
});

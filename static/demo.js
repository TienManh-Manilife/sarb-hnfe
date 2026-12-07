'use strict';

const hfForm = document.getElementById('hf-form');
const hfInput = document.getElementById('hf-url');
const hfLink = document.getElementById('hf-open');
const hfStatus = document.getElementById('hf-status');

function parseHuggingFaceUrl(value) {
  try {
    const url = new URL(value);
    const host = url.hostname;
    const isHuggingFace = host === 'huggingface.co' ||
      host.endsWith('.huggingface.co') || host.endsWith('.hf.space');

    if (url.protocol === 'https:' && isHuggingFace &&
        !url.username && !url.password && !url.port) {
      return url;
    }
  } catch {
    return null;
  }
  return null;
}

function showHuggingFaceUrl(url) {
  hfInput.value = url.href;
  hfLink.href = url.href;
  hfLink.hidden = false;
}

function readSavedHuggingFaceUrl() {
  try {
    return parseHuggingFaceUrl(localStorage.getItem('hfUrl')) ||
      parseHuggingFaceUrl(localStorage.getItem('hfSpace'));
  } catch {
    return null;
  }
}

hfForm.addEventListener('submit', event => {
  event.preventDefault();
  const url = parseHuggingFaceUrl(hfInput.value.trim());

  if (!url) {
    hfStatus.textContent = 'Nhập URL HTTPS thuộc huggingface.co hoặc hf.space.';
    return;
  }

  showHuggingFaceUrl(url);
  try {
    localStorage.setItem('hfUrl', url.href);
    hfStatus.textContent = 'Đã lưu liên kết trên trình duyệt này.';
  } catch {
    hfStatus.textContent = 'Liên kết có thể mở trong phiên này. Trình duyệt không cho lưu.';
  }
});

const savedHuggingFaceUrl = readSavedHuggingFaceUrl();
if (savedHuggingFaceUrl) {
  showHuggingFaceUrl(savedHuggingFaceUrl);
} else {
  fetch('/api/config')
    .then(response => response.ok ? response.json() : {})
    .then(config => {
      const url = parseHuggingFaceUrl(config.hf_url) ||
        parseHuggingFaceUrl(config.hf_space_url);
      if (url && !hfInput.value) showHuggingFaceUrl(url);
    })
    .catch(() => {});
}

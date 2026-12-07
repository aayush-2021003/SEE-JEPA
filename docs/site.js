'use strict';

const sampleSelect = document.getElementById('sample-select');
const sampleTitle = document.getElementById('sample-title');
const sampleImage = document.getElementById('sample-image');
const sampleFull = document.getElementById('sample-full');
const galleryGrid = document.getElementById('gallery-grid');
const viewer = document.querySelector('.viewer');
const previousButton = document.getElementById('previous-sample');
const nextButton = document.getElementById('next-sample');
const sampleCount = 21;

function sampleId(number) {
  return String(number).padStart(2, '0');
}

function samplePath(number) {
  return 'inference_images/example_s' + sampleId(number) + '.jpeg';
}

function sampleAlt(number) {
  return 'Seven-panel comparison for example ' + sampleId(number) + ': observed context, true frame, target-informed Cosmos reconstruction, linear readout, latent-MSE readout, AlexNet image-loss readout, and VGG image-loss readout.';
}

for (let number = 1; number <= sampleCount; number += 1) {
  const option = document.createElement('option');
  option.value = String(number);
  option.textContent = 'Example ' + sampleId(number);
  sampleSelect.appendChild(option);

  const tile = document.createElement('button');
  tile.type = 'button';
  tile.className = 'gallery-tile';
  tile.setAttribute('aria-label', 'Show example ' + sampleId(number));
  tile.dataset.sample = String(number);

  const thumb = document.createElement('img');
  thumb.src = samplePath(number);
  thumb.alt = '';
  thumb.loading = 'lazy';
  const caption = document.createElement('span');
  caption.textContent = 'Example ' + sampleId(number);
  tile.append(thumb, caption);
  tile.addEventListener('click', function () {
    showSample(number, true);
  });
  galleryGrid.appendChild(tile);
}

let currentSample = 1;

function showSample(number, moveToViewer) {
  if (!Number.isInteger(number) || number < 1 || number > sampleCount) return;
  currentSample = number;
  sampleTitle.textContent = 'Example ' + sampleId(number) + ' of ' + sampleCount;
  sampleSelect.value = String(number);
  sampleImage.src = samplePath(number);
  sampleImage.alt = sampleAlt(number);
  sampleFull.href = samplePath(number);
  galleryGrid.querySelectorAll('.gallery-tile').forEach(function (tile) {
    tile.setAttribute('aria-pressed', tile.dataset.sample === String(number) ? 'true' : 'false');
  });
  const nextUrl = new URL(window.location.href);
  nextUrl.searchParams.set('sample', sampleId(number));
  window.history.replaceState(null, '', nextUrl);
  if (moveToViewer) viewer.scrollIntoView({ behavior: 'smooth', block: 'start' });
}

sampleSelect.addEventListener('change', function () {
  showSample(Number(sampleSelect.value), false);
});
previousButton.addEventListener('click', function () {
  showSample(currentSample === 1 ? sampleCount : currentSample - 1, false);
});
nextButton.addEventListener('click', function () {
  showSample(currentSample === sampleCount ? 1 : currentSample + 1, false);
});

const requestedSample = Number(new URL(window.location.href).searchParams.get('sample'));
showSample(Number.isInteger(requestedSample) && requestedSample >= 1 && requestedSample <= sampleCount ? requestedSample : 1, false);

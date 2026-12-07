'use strict';

const sampleCount = 21;
const sampleSelect = document.getElementById('sample-select');
const sampleTitle = document.getElementById('sample-title');
const samplePanels = document.getElementById('sample-panels');
const sampleFull = document.getElementById('sample-full');
const galleryGrid = document.getElementById('gallery-grid');
const viewer = document.querySelector('.example-viewer');
const previousButton = document.getElementById('previous-sample');
const nextButton = document.getElementById('next-sample');

const panelLabels = [
  ['Observed context', 'Frames 1–14'],
  ['Ground truth', 'Frame 15'],
  ['Cosmos reconstruction', 'Target-informed reference'],
  ['Linear readout', 'Predicted features'],
  ['Latent-MSE readout', 'Predicted features'],
  ['RGB + AlexNet-LPIPS', 'Predicted features'],
  ['RGB + VGG-LPIPS', 'Predicted features']
];

function sampleId(number) {
  return String(number).padStart(2, '0');
}

function samplePath(number) {
  return 'inference_images/example_s' + sampleId(number) + '.jpeg';
}

for (let number = 1; number <= sampleCount; number += 1) {
  const option = document.createElement('option');
  option.value = String(number);
  option.textContent = 'Example ' + sampleId(number);
  sampleSelect.appendChild(option);

  const tile = document.createElement('button');
  tile.type = 'button';
  tile.className = 'gallery-tile';
  tile.dataset.sample = String(number);
  tile.setAttribute('aria-label', 'Show example ' + sampleId(number));

  const preview = document.createElement('span');
  preview.className = 'gallery-preview';
  preview.style.backgroundImage = 'url("' + samplePath(number) + '")';
  preview.setAttribute('aria-hidden', 'true');

  const caption = document.createElement('span');
  caption.textContent = 'Example ' + sampleId(number);
  tile.append(preview, caption);
  tile.addEventListener('click', function () {
    showSample(number, true, true);
  });
  galleryGrid.appendChild(tile);
}

let currentSample = 1;

function showSample(number, moveToViewer, updateUrl) {
  if (!Number.isInteger(number) || number < 1 || number > sampleCount) return;
  currentSample = number;
  sampleTitle.textContent = 'Example ' + sampleId(number) + ' of ' + sampleCount;
  sampleSelect.value = String(number);
  sampleFull.href = samplePath(number);

  const cards = document.createDocumentFragment();
  panelLabels.forEach(function (label, index) {
    const card = document.createElement('figure');
    card.className = 'panel-card';
    const crop = document.createElement('div');
    crop.className = 'panel-crop';
    crop.style.backgroundImage = 'url("' + samplePath(number) + '")';
    crop.style.backgroundPosition = String(index * 100 / 6) + '% 50%';
    crop.setAttribute('role', 'img');
    crop.setAttribute('aria-label', label[0] + ' for test example ' + sampleId(number));
    const caption = document.createElement('figcaption');
    caption.textContent = label[0];
    const detail = document.createElement('small');
    detail.textContent = label[1];
    caption.appendChild(detail);
    card.append(crop, caption);
    cards.appendChild(card);
  });
  samplePanels.replaceChildren(cards);

  galleryGrid.querySelectorAll('.gallery-tile').forEach(function (tile) {
    tile.setAttribute('aria-pressed', tile.dataset.sample === String(number) ? 'true' : 'false');
  });

  if (updateUrl) {
    const nextUrl = new URL(window.location.href);
    nextUrl.searchParams.set('sample', sampleId(number));
    window.history.replaceState(null, '', nextUrl);
  }
  if (moveToViewer) viewer.scrollIntoView({ behavior: 'smooth', block: 'start' });
}

sampleSelect.addEventListener('change', function () {
  showSample(Number(sampleSelect.value), false, true);
});
previousButton.addEventListener('click', function () {
  showSample(currentSample === 1 ? sampleCount : currentSample - 1, false, true);
});
nextButton.addEventListener('click', function () {
  showSample(currentSample === sampleCount ? 1 : currentSample + 1, false, true);
});

const requestedSample = Number(new URL(window.location.href).searchParams.get('sample'));
showSample(Number.isInteger(requestedSample) && requestedSample >= 1 && requestedSample <= sampleCount ? requestedSample : 1, false, false);

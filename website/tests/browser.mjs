import assert from 'node:assert/strict'
import { chromium } from 'playwright'

const browser = await chromium.launch({ channel: process.env.CHROME_CHANNEL || 'chrome' })
const base = process.env.BASE || 'http://127.0.0.1:5173/'
const errors = []
try {
  const page = await browser.newPage({ reducedMotion: 'reduce' })
  page.setDefaultTimeout(10000)
  page.on('pageerror', e => errors.push(e.message))
  await page.goto(base, { waitUntil: 'networkidle' })
  await page.locator('.matrix').waitFor()
  for (const width of [320, 390, 768, 820, 1024, 1280, 1440, 1920]) {
    await page.setViewportSize({ width, height: 880 })
    await page.waitForTimeout(150)
    assert.equal(await page.evaluate(() => document.documentElement.scrollWidth), width)
    assert.equal(await page.locator('h1').evaluate(el => Math.round(el.offsetHeight / parseFloat(getComputedStyle(el).lineHeight))), 2)
  }
  await page.getByText('Explore the Project').click()
  await page.waitForURL('**/#how-it-works')
  await page.getByRole('link', { name: 'Results', exact: true }).click()
  for (const [name, text] of [['Validation', '26 of 28'], ['UCF-Crime', '33 of 42'], ['Test', '23 of 27']]) {
    await page.getByRole('button', { name, exact: true }).click()
    assert.ok((await page.locator('.results').innerText()).includes(text))
  }
  await page.locator('.recharts-bar-rectangle').first().hover()
  await page.locator('.tip').waitFor()
  await page.setViewportSize({ width: 390, height: 844 })
  await page.getByLabel('Open menu').click()
  await page.keyboard.press('Escape')
  assert.ok(await page.getByLabel('Open menu').isVisible())
  await page.getByLabel('Open menu').click()
  await page.getByRole('link', { name: 'AI Model' }).click()
  await page.waitForURL('**/#model')
  assert.ok(!await page.locator('nav').isVisible())
  await page.getByText('View Demo', { exact:true }).click()
  await page.waitForURL('**/#demo')
  const upload = page.locator('input[type=file]')
  const submit = page.getByRole('button', { name: 'Analyze clip' })
  await upload.setInputFiles({name:'invalid.txt', mimeType:'text/plain', buffer:Buffer.from('test')})
  await page.getByRole('alert').waitFor()
  assert.ok(await submit.isDisabled())

  if (process.env.DEMO_CLIP) {
    await page.locator('.model-status').waitFor()
    await upload.setInputFiles(process.env.DEMO_CLIP)
    const response = page.waitForResponse('**/api/analyze', { timeout: 190000 })
    await submit.click()
    assert.equal((await response).status(), 200)
    await page.getByText(/Flagged for review|Below review threshold/).waitFor()
    const report = await page.locator('.report').innerText()
    assert.match(report, /Peak model score \d+\.\d+%/)
    assert.match(report, /Peak window/)
    console.log('Local inference', report)
    await page.getByLabel('Remove video').click()
    assert.ok(await submit.isDisabled())
  }
  await page.route('**/api/status', route => route.fulfill({ json: { ready:false, error:'Missing checkpoint' } }))
  await page.reload()
  await page.getByText('Inference unavailable').waitFor()
  assert.ok(await submit.isDisabled())
  await page.unroute('**/api/status')
  await page.getByText('Reconnect').click()
  await page.waitForFunction(() => !document.body.innerText.includes('Checking local model'))
  assert.deepEqual(errors, [])
  console.log('Responsive layout, navigation, charts and demo checks passed')
} finally {
  await browser.close()
}

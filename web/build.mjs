import { createServer } from 'node:http';
import { mkdir, readFile, writeFile } from 'node:fs/promises';
import { fileURLToPath } from 'node:url';

// Only the assets named here enter the deployable, offline HTML file.
const source = name => new URL(name, import.meta.url);
async function bundle() {
  const [page, css, js, font, license] = await Promise.all([
    readFile(source('index.html'), 'utf8'),
    readFile(source('styles.css'), 'utf8'),
    readFile(source('lab.js'), 'utf8'),
    readFile(source('assets/Anuphan.ttf')),
    readFile(source('assets/OFL.txt'), 'utf8')
  ]);
  const styles = css.replace('./assets/Anuphan.ttf', 'data:font/ttf;base64,' + font.toString('base64'));
  return page
    .replace('<link rel="stylesheet" href="./styles.css">', () => '<style>\n/* ' + license.trim() + ' */\n' + styles + '\n</style>')
    .replace('<script src="./lab.js"></script>', () => '<script>\n' + js + '\n</script>');
}

if (process.argv.includes('--serve')) {
  const server = createServer(async (request, response) => {
    const pathname = new URL(request.url, 'http://localhost').pathname;
    if (pathname !== '/' && pathname !== '/index.html') {
      response.writeHead(pathname === '/favicon.ico' ? 204 : 404).end();
      return;
    }
    try {
      const html = await bundle();
      response.writeHead(200, { 'Content-Type': 'text/html; charset=utf-8', 'Cache-Control': 'no-store' }).end(html);
    } catch (error) {
      console.error(error);
      response.writeHead(500).end('Unable to build the page.');
    }
  });
  server.listen(Number(process.env.PORT ?? 4173), '127.0.0.1', () => {
    console.log('http://127.0.0.1:' + server.address().port + '/');
  });
} else {
  const output = source('../docs/index.html');
  await mkdir(new URL('.', output), { recursive: true });
  await writeFile(output, await bundle());
  console.log(fileURLToPath(output));
}

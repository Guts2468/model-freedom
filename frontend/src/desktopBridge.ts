export interface DesktopBridge {
  pickGgufFile: () => Promise<string> | string;
  pickDirectory: () => Promise<string> | string;
  pickFiles?: () => Promise<string[]> | string[];
}

declare global {
  interface Window {
    qt?: { webChannelTransport?: unknown };
    QWebChannel?: new (
      transport: unknown,
      callback: (channel: { objects: { desktop?: DesktopBridge } }) => void,
    ) => void;
    modelFreedomDesktop?: DesktopBridge;
  }
}

let bridgePromise: Promise<DesktopBridge | null> | null = null;

function loadWebChannelScript(): Promise<void> {
  if (window.QWebChannel) {
    return Promise.resolve();
  }
  return new Promise((resolve, reject) => {
    const script = document.createElement('script');
    // qrc:///qtwebchannel/qwebchannel.js is blocked by Chromium's local-resource
    // policy for pages served over http, so the desktop bundle ships its own
    // same-origin copy (frontend/public/qwebchannel.js).
    script.src = '/qwebchannel.js';
    script.onload = () => resolve();
    script.onerror = () => reject(new Error('Qt WebChannel script unavailable'));
    document.head.appendChild(script);
  });
}

export function getDesktopBridge(): Promise<DesktopBridge | null> {
  if (window.modelFreedomDesktop) {
    return Promise.resolve(window.modelFreedomDesktop);
  }
  if (!window.qt?.webChannelTransport) {
    return Promise.resolve(null);
  }
  if (!bridgePromise) {
    bridgePromise = loadWebChannelScript()
      .then(
        () =>
          new Promise<DesktopBridge | null>(resolve => {
            if (!window.QWebChannel || !window.qt?.webChannelTransport) {
              resolve(null);
              return;
            }
            new window.QWebChannel(window.qt.webChannelTransport, channel => {
              const desktop = channel.objects.desktop ?? null;
              if (desktop) {
                window.modelFreedomDesktop = desktop;
              }
              resolve(desktop);
            });
          }),
      )
      .catch(() => null);
  }
  return bridgePromise;
}

export async function pickGgufFile(): Promise<string | null> {
  const bridge = await getDesktopBridge();
  if (bridge) {
    const path = await Promise.resolve(bridge.pickGgufFile());
    return path || null;
  }
  return null;
}

export async function pickDirectory(): Promise<string | null> {
  const bridge = await getDesktopBridge();
  if (bridge) {
    const path = await Promise.resolve(bridge.pickDirectory());
    return path || null;
  }
  return null;
}

export async function pickFiles(): Promise<string[]> {
  const bridge = await getDesktopBridge();
  if (bridge && bridge.pickFiles) {
    const paths = await Promise.resolve(bridge.pickFiles());
    return Array.isArray(paths) ? paths.filter(Boolean) : [];
  }
  return [];
}

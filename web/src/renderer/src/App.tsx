import { useEffect, useRef } from "react";
import { LeftSidebar } from "./components/LeftSidebar";
import { MainSection } from "./components/MainSection";
import { RightSidebar } from "./components/RightSidebar";
import { useLayoutStore } from "./stores/layoutStore";
import "./styles.css";

// Overall layout: left sidebar | main section | right sidebar.
export default function App() {
  const leftOpen = useLayoutStore((state) => state.leftOpen);
  const rightOpen = useLayoutStore((state) => state.rightOpen);
  const shellRef = useRef<HTMLDivElement>(null);

  useEffect(() => {
    document.body.dataset.left = leftOpen ? "open" : "closed";
  }, [leftOpen]);

  useEffect(() => {
    window.api
      ?.getAppInfo()
      .then((info) => {
        document.body.dataset.platform = info.platform;
      })
      .catch(() => {});
  }, []);

  // Pointer-lit specular highlight: light follows the cursor across the glass.
  useEffect(() => {
    if (window.matchMedia("(prefers-reduced-motion: reduce)").matches) return;
    const shell = shellRef.current;
    if (!shell) return;

    let frame = 0;
    const onPointerMove = (event: PointerEvent) => {
      if (frame) return;
      frame = requestAnimationFrame(() => {
        frame = 0;
        shell.style.setProperty("--glass-x", `${event.clientX}px`);
        shell.style.setProperty("--glass-y", `${event.clientY}px`);
      });
    };

    window.addEventListener("pointermove", onPointerMove);
    return () => {
      window.removeEventListener("pointermove", onPointerMove);
      if (frame) cancelAnimationFrame(frame);
    };
  }, []);

  return (
    <div ref={shellRef} className="app-shell">
      {leftOpen && <LeftSidebar />}
      <MainSection />
      {rightOpen && <RightSidebar />}
      <div className="titlebar-drag" aria-hidden="true" />
    </div>
  );
}

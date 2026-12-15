import { useLayoutStore } from "../../stores/layoutStore";
import "./styles.css";

function PanelLeftIcon() {
  return (
    <svg viewBox="0 0 24 24" aria-hidden="true">
      <rect x="3" y="4" width="18" height="16" rx="2" />
      <path d="M9 4v16" />
    </svg>
  );
}

function PanelRightIcon() {
  return (
    <svg viewBox="0 0 24 24" aria-hidden="true">
      <rect x="3" y="4" width="18" height="16" rx="2" />
      <path d="M15 4v16" />
    </svg>
  );
}

export function MainSection() {
  const leftOpen = useLayoutStore((state) => state.leftOpen);
  const rightOpen = useLayoutStore((state) => state.rightOpen);
  const toggleLeft = useLayoutStore((state) => state.toggleLeft);
  const toggleRight = useLayoutStore((state) => state.toggleRight);

  return (
    <main className="workspace">
      <div className="controls">
        <button
          className={`icon-button${leftOpen ? " active" : ""}`}
          type="button"
          title="Toggle left sidebar"
          onClick={toggleLeft}
        >
          <PanelLeftIcon />
        </button>
        <button
          className={`icon-button${rightOpen ? " active" : ""}`}
          type="button"
          title="Toggle right sidebar"
          onClick={toggleRight}
        >
          <PanelRightIcon />
        </button>
      </div>

      <section className="workspace-body">
        <div className="placeholder">
          <h1>Workspace</h1>
          <p className="muted">Main section</p>
        </div>
      </section>
    </main>
  );
}

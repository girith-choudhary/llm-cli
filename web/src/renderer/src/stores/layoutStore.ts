import { create } from "zustand";

interface LayoutState {
  leftOpen: boolean;
  rightOpen: boolean;
  toggleLeft: () => void;
  toggleRight: () => void;
}

export const useLayoutStore = create<LayoutState>((set) => ({
  leftOpen: true,
  rightOpen: true,
  toggleLeft: () => set((state) => ({ leftOpen: !state.leftOpen })),
  toggleRight: () => set((state) => ({ rightOpen: !state.rightOpen })),
}));

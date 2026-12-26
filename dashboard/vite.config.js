import { defineConfig } from "vite";
import react from "@vitejs/plugin-react";

// base relative : le site construit fonctionne aussi dans un sous-dossier (GitHub Pages)
export default defineConfig({ base: "./", plugins: [react()] });

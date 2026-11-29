# Pathfinder frontend

React 19 interface for Pathfinder. It talks to the API at `http://localhost:8000/api/v1`.

Setup for the whole project, including the backend and the optional Windows launcher, is in the [repository README](../README.md).

## Requirements

* Node.js **20.19 or newer**, or **22.12 or newer**
* npm
* The backend running on port **8000**

## Scripts

```bash
npm install
npm run dev
```

The dev server is at **http://localhost:5173**.

| Script | What it does |
| :--- | :--- |
| `npm run dev` | Start the Vite dev server |
| `npm run lint` | Run ESLint |
| `npm run build` | Production build into `dist/` |
| `npm run preview` | Serve the production build locally |

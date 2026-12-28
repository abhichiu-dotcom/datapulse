import { useParams } from "react-router-dom";
import { useDataset } from "./api";

const KEY = "datapulse.dataset";
/** The last opened dataset, so the sidebar can link straight back to it. */
export const remembered = () => { try { return localStorage.getItem(KEY); } catch { return null; } };
export const remember = (id: string | null) => { try { if (id) localStorage.setItem(KEY, id); else localStorage.removeItem(KEY); } catch { /* storage is optional */ } };

export function useCurrentDataset() {
  const { id } = useParams();
  const q = useDataset(id);
  if (id && q.data) remember(id);
  return { ...q, id: id! };
}

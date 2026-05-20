import { QueryClient } from '@tanstack/react-query';

// Dashboard-Daten sind für die Evaluation stabil genug — Refetch nur gezielt nach Mutationen
export const queryClient = new QueryClient({
  defaultOptions: {
    queries: {
      staleTime: 5 * 60 * 1000,
      gcTime: 45 * 60 * 1000,
      retry: 1,
      refetchOnWindowFocus: false,
      refetchOnReconnect: true,
    },
  },
});

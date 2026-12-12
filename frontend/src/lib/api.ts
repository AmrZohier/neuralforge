import { invoke } from '@tauri-apps/api/core';

// Default API URL when running in dev without Tauri
const BASE_URL = import.meta.env.VITE_API_URL || 'http://127.0.0.1:8000';

class ApiClient {
  private token: string | null = null;
  private tokenPromise: Promise<string> | null = null;

  async getToken(): Promise<string> {
    if (this.token) return this.token;
    
    // Ensure we only request the token once
    if (!this.tokenPromise) {
      this.tokenPromise = (async () => {
        try {
          // Attempt to get token from Tauri backend
          // The Tauri sidecar generates this token
          const token = await invoke<string>('get_auth_token');
          this.token = token;
          return token;
        } catch (e) {
          console.warn("Could not get token from Tauri, using dev stub token");
          // In pure web dev mode, we'll need to bypass or mock the token
          return "dev-stub-token";
        }
      })();
    }
    return this.tokenPromise;
  }

  async fetch<T>(path: string, options: RequestInit = {}): Promise<T> {
    const token = await this.getToken();
    
    const headers = new Headers(options.headers);
    headers.set('Authorization', `Bearer ${token}`);
    
    if (!(options.body instanceof FormData)) {
      headers.set('Content-Type', 'application/json');
    }

    const response = await fetch(`${BASE_URL}${path}`, {
      ...options,
      headers,
    });

    if (!response.ok) {
      let errorMessage = response.statusText;
      try {
        const errJson = await response.json();
        errorMessage = errJson.detail || errJson.message || errorMessage;
      } catch (e) {
        // Not JSON
      }
      throw new Error(`API Error ${response.status}: ${errorMessage}`);
    }

    return response.json() as Promise<T>;
  }

  get(path: string, options?: RequestInit) {
    return this.fetch(path, { ...options, method: 'GET' });
  }

  post(path: string, body: any, options?: RequestInit) {
    return this.fetch(path, {
      ...options,
      method: 'POST',
      body: JSON.stringify(body),
    });
  }

  put(path: string, body: any, options?: RequestInit) {
    return this.fetch(path, {
      ...options,
      method: 'PUT',
      body: JSON.stringify(body),
    });
  }

  delete(path: string, options?: RequestInit) {
    return this.fetch(path, { ...options, method: 'DELETE' });
  }

  async upload(path: string, file: File) {
    const token = await this.getToken();
    const formData = new FormData();
    formData.append('file', file);

    const response = await fetch(`${BASE_URL}${path}`, {
      method: 'POST',
      headers: { 'Authorization': `Bearer ${token}` },
      body: formData,
    });

    if (!response.ok) {
      let errorMessage = response.statusText;
      try {
        const errJson = await response.json();
        errorMessage = errJson.detail || errJson.message || errorMessage;
      } catch (e) { /* Not JSON */ }
      throw new Error(`API Error ${response.status}: ${errorMessage}`);
    }

    return response.json();
  }
}

export const api = new ApiClient();

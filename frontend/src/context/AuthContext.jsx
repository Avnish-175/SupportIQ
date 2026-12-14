import { createContext, useCallback, useContext, useEffect, useState } from "react";
import {
  clearAuthToken,
  fetchCurrentUser,
  fetchOrganizations,
  getAuthToken,
  loginUser,
  registerUser,
  setAuthToken,
} from "../api/client";

const AuthContext = createContext(null);
const ORG_STORAGE_KEY = "supportiq_selected_org_id";

export function AuthProvider({ children }) {
  const [user, setUser] = useState(null);
  const [organizations, setOrganizations] = useState([]);
  const [selectedOrgId, setSelectedOrgId] = useState(
    () => localStorage.getItem(ORG_STORAGE_KEY) || ""
  );
  const [loading, setLoading] = useState(true);

  const loadSession = useCallback(async () => {
    const token = getAuthToken();
    if (!token) {
      setUser(null);
      setOrganizations([]);
      setLoading(false);
      return;
    }

    try {
      const [me, orgs] = await Promise.all([
        fetchCurrentUser(),
        fetchOrganizations(),
      ]);
      setUser(me);
      setOrganizations(orgs);
    } catch {
      clearAuthToken();
      localStorage.removeItem(ORG_STORAGE_KEY);
      setUser(null);
      setOrganizations([]);
    } finally {
      setLoading(false);
    }
  }, []);

  useEffect(() => {
    loadSession();
  }, [loadSession]);

  const login = async (credentials) => {
    const data = await loginUser(credentials);
    setAuthToken(data.access_token);
    setUser(data.user);
    const orgs = await fetchOrganizations();
    setOrganizations(orgs);
    return data.user;
  };

  const register = async (payload) => {
    const data = await registerUser(payload);
    setAuthToken(data.access_token);
    setUser(data.user);
    setOrganizations([]);
    return data.user;
  };

  const logout = () => {
    clearAuthToken();
    localStorage.removeItem(ORG_STORAGE_KEY);
    setUser(null);
    setOrganizations([]);
    setSelectedOrgId("");
  };

  const refreshOrganizations = async () => {
    const orgs = await fetchOrganizations();
    setOrganizations(orgs);
    return orgs;
  };

  const selectOrganization = (orgId) => {
    setSelectedOrgId(orgId);
    if (orgId) {
      localStorage.setItem(ORG_STORAGE_KEY, orgId);
    } else {
      localStorage.removeItem(ORG_STORAGE_KEY);
    }
  };

  const selectedOrganization =
    organizations.find((org) => org.id === selectedOrgId) || null;

  return (
    <AuthContext.Provider
      value={{
        user,
        organizations,
        selectedOrganization,
        loading,
        login,
        register,
        logout,
        refreshOrganizations,
        selectOrganization,
      }}
    >
      {children}
    </AuthContext.Provider>
  );
}

export function useAuth() {
  const ctx = useContext(AuthContext);
  if (!ctx) {
    throw new Error("useAuth must be used within an AuthProvider");
  }
  return ctx;
}
